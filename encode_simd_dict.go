// Copyright 2026 MinIO Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package minlz

import (
	"encoding/binary"
	"math/bits"
	"sync"

	"github.com/minio/minlz/internal/pivco"
)

const (
	// Dirty-slot tracking thresholds for dictionary hash table reset.
	// When len(src) <= maxSrc, mutated table indices are recorded and only those
	// slots are restored from the immutable *Dict template table on the next call.
	dictSFDirtyMaxSrc   = 4096
	dictSFDirtyCap      = 4096
	dictFastDirtyMaxSrc = 8192
	dictFastDirtyCap    = 8192
	dictBalDirtyMaxSrc  = 32768
	dictBalDirtyCap     = 32768
	dictSmDirtyMaxSrc   = 128 << 10
	dictSmDirtyCap      = 128 << 10

	// dictSrcSlack is the trailing zero padding appended after src in dictSrc
	// so 8-byte loads stay in bounds.
	dictSrcSlack = 16
)

// DictEncoder encodes blocks using a prefix dictionary while reusing its
// internal buffers, dictionary prefix cache, and pre-seeded LZ77 hash tables
// across calls.
//
// A DictEncoder is not safe for concurrent use by multiple goroutines.
// Multiple goroutines may each hold their own DictEncoder while sharing the
// same immutable *Dict.
type DictEncoder struct {
	level    int
	simd     simdEncoder
	dictSrc  []byte
	histDict *Dict
	tabDict  *Dict

	sfTab       *[1 << 13]uint32
	sfDict      *Dict
	sfDirty     []uint32
	sfDirtyFull bool

	fastTab       *[1 << 15]uint32
	fastDict      *Dict
	fastDirty     []uint32
	fastDirtyFull bool

	balLTab      *[1 << 17]uint32
	balSTab      *[1 << 14]uint32
	balDict      *Dict
	balLDirty    []uint32
	balSDirty    []uint32
	balDirtyFull bool

	smLTab      *[1 << bestLTableBits]uint64
	smSTab      *[1 << bestSTableBits]uint64
	smDict      *Dict
	smLDirty    []uint32
	smSDirty    []uint32
	smDirtyFull bool
}

// NewDictEncoder returns a reusable DictEncoder configured for level.
// Supported levels are LevelSuperFastSIMD, LevelFastestSIMD, LevelBalancedSIMD,
// LevelSmallestSIMD (and their LevelSIMDDelta variants), LevelUncompressed, as
// well as the corresponding non-SIMD levels mapped to their SIMD equivalents.
// Invalid levels cause Encode to return ErrInvalidLevel.
func NewDictEncoder(level int) *DictEncoder {
	return &DictEncoder{level: level}
}

// dictEncoderPools pools DictEncoder instances per normalized SIMD level tier
// so fast-level callers never retain large Smallest hash tables.
var dictEncoderPools [4]sync.Pool

// normalizeDictLevel maps level to its canonical dictionary SIMD level and pool slot.
func normalizeDictLevel(level int) (normLevel int, slot int, ok bool) {
	switch level {
	case LevelUncompressed:
		return LevelUncompressed, -1, true
	case LevelSuperFast, LevelSuperFastSIMD:
		return LevelSuperFastSIMD, 0, true
	case LevelSuperFastSIMD | LevelSIMDDelta:
		return LevelSuperFastSIMD | LevelSIMDDelta, 0, true
	case LevelFastest, LevelFastestSIMD:
		return LevelFastestSIMD, 1, true
	case LevelFastestSIMD | LevelSIMDDelta:
		return LevelFastestSIMD | LevelSIMDDelta, 1, true
	case LevelBalanced, LevelBalancedSIMD:
		return LevelBalancedSIMD, 2, true
	case LevelBalancedSIMD | LevelSIMDDelta:
		return LevelBalancedSIMD | LevelSIMDDelta, 2, true
	case LevelSmallest, LevelSmallestSIMD, LevelUltra, LevelUltraSIMD:
		return LevelSmallestSIMD, 3, true
	default:
		return 0, -1, false
	}
}

// EncodeDict returns the dictionary-encoded form of src using prefix dictionary d.
// If d is nil, EncodeDict delegates to Encode.
//
// The returned slice may be a sub-slice of dst if dst has enough capacity to
// hold MaxEncodedLen(len(src)) bytes. Otherwise a newly allocated slice is returned.
// The dst and src slices must not overlap.
func EncodeDict(dst, src []byte, level int, d *Dict) ([]byte, error) {
	if d == nil {
		return Encode(dst, src, level)
	}
	normLevel, slot, ok := normalizeDictLevel(level)
	if !ok {
		return nil, ErrInvalidLevel
	}
	if normLevel == LevelUncompressed {
		n := MaxEncodedLen(len(src))
		if n < 0 {
			return nil, ErrTooLarge
		}
		if cap(dst) < n {
			dst = make([]byte, n)
		} else {
			dst = dst[:n]
		}
		return encodeUncompressed(dst[:0], src), nil
	}
	enc, _ := dictEncoderPools[slot].Get().(*DictEncoder)
	if enc == nil {
		enc = NewDictEncoder(normLevel)
	} else {
		enc.level = normLevel
	}
	out, err := enc.Encode(dst, src, d)
	dictEncoderPools[slot].Put(enc)
	return out, err
}

// Encode encodes src into dst using prefix dictionary d, reusing internal
// buffers and hash tables across calls.
// If d is nil, Encode delegates to Encode(dst, src, level).
//
// Steady-state calls with a caller-provided dst of capacity >= MaxEncodedLen(len(src))
// perform zero heap allocations. The dst and src slices must not overlap.
func (enc *DictEncoder) Encode(dst, src []byte, d *Dict) ([]byte, error) {
	if d == nil {
		return Encode(dst, src, enc.level)
	}
	normLevel, _, ok := normalizeDictLevel(enc.level)
	if !ok {
		return nil, ErrInvalidLevel
	}
	maxLen := MaxEncodedLen(len(src))
	if maxLen < 0 {
		return nil, ErrTooLarge
	}
	if cap(dst) < maxLen {
		dst = make([]byte, maxLen)
	} else {
		dst = dst[:maxLen]
	}
	if normLevel == LevelUncompressed || len(src) <= simdMinSaving {
		return encodeUncompressed(dst[:0], src), nil
	}

	dictLen := len(d.content)
	need := dictLen + len(src) + dictSrcSlack
	if cap(enc.dictSrc) < need {
		buf := make([]byte, need)
		copy(buf[:dictLen], d.content)
		enc.dictSrc = buf
		enc.histDict = d
	} else if enc.histDict != d {
		enc.dictSrc = enc.dictSrc[:need]
		copy(enc.dictSrc[:dictLen], d.content)
		enc.histDict = d
	} else {
		enc.dictSrc = enc.dictSrc[:need]
	}
	copy(enc.dictSrc[dictLen:dictLen+len(src)], src)
	clear(enc.dictSrc[dictLen+len(src) : need])
	workSrc := enc.dictSrc[:dictLen+len(src)]

	n := enc.encodeBlockDict(dst[1:], workSrc, dictLen, normLevel, d)
	if n > 0 {
		dst[0] = 0
		return dst[:1+n], nil
	}
	return encodeUncompressed(dst[:0], src), nil
}

// encodeBlockDict encodes workSrc[dictLen:] as a SIMD block without its leading
// indicator byte, using workSrc[:dictLen] as prefix dictionary history.
func (enc *DictEncoder) encodeBlockDict(dst, workSrc []byte, dictLen, level int, d *Dict) int {
	e := &enc.simd
	e.freeTables = false
	e.ultraLong = false
	e.out = dst[:0:len(dst)]

	srcLen := len(workSrc) - dictLen
	delta := 0
	if level&LevelSIMDDelta != 0 {
		delta = -1
	}
	e.splitLits = level == LevelSmallestSIMD
	e.fastCode, e.litSave = 0, 0
	e.noOverlap, e.budget = simdNoOverlap, false

	switch level &^ LevelSIMDDelta {
	case LevelSuperFastSIMD:
		e.fastCode, e.litSave = 1, 4
		if delta == 0 {
			e.noOverlap, e.budget = true, !simdNoOverlap
		}
		e.resetDict(workSrc, dictLen, delta, srcLen>>3)
		enc.prepareTables(d)
		enc.parseSuperFastDict(workSrc, dictLen, d)
	case LevelFastestSIMD:
		e.fastCode, e.litSave = 4096, 5
		e.resetDict(workSrc, dictLen, delta, srcLen>>5)
		enc.prepareTables(d)
		enc.parseFastestDict(workSrc, dictLen, d)
	case LevelBalancedSIMD:
		e.resetDict(workSrc, dictLen, delta, srcLen>>5)
		enc.prepareTables(d)
		enc.parseBalancedDict(workSrc, dictLen, d)
	default:
		e.resetDict(workSrc, dictLen, 256, 0)
		enc.prepareTables(d)
		enc.parseSmallestDict(workSrc, dictLen, d)
	}
	if e.nTok > 0 {
		e.endChunk()
	}
	if debugEncode && e.pos != len(workSrc) {
		panic("dict operations do not cover the block")
	}
	n := e.finish()
	// Clear references to caller/temporary slices.
	e.src, e.tail, e.out = nil, nil, nil
	return n
}

// resetDict initializes e for encoding workSrc[dictLen:] with prefix history
// workSrc[:dictLen]. The block header encodes decoded size len(workSrc)-dictLen.
func (e *simdEncoder) resetDict(workSrc []byte, dictLen, deltaDiv, save int) {
	n := len(workSrc) - dictLen
	size := n
	if deltaDiv > 0 {
		size += n
	}
	if cap(e.buf) < size {
		e.buf = make([]byte, size)
	}
	e.lits, e.dlits = e.buf[:n], e.buf[n:size]
	if deltaDiv < 0 {
		e.dlits = e.lits
	}
	e.out = binary.AppendUvarint(e.out[:0], simdBlockType<<24|uint64(n))
	e.out = append(e.out, simdChunkLimit)

	chunks := n/2/simdChunkOps + 2
	parts := n/pivco.MaxBlockSize + chunks + 2
	if cap(e.chunkRecs) < chunks*simdRecordMax {
		e.chunkRecs, e.switches = make([]byte, 0, chunks*simdRecordMax), make([]int, 0, chunks+2)
	}
	if cap(e.litRecs) < parts*(3+128) {
		e.litRecs = make([]byte, 0, parts*(3+128))
	}
	e.chunkRecs, e.switches = e.chunkRecs[:0], e.switches[:0]
	e.nTok, e.nLL, e.nOffc, e.nEsc, e.nRaw, e.nLits, e.chunks = 0, 0, 0, 0, 0, 0, 0
	e.opLits, e.chunkLits = 0, 0
	e.acc, e.nacc, e.overlap, e.deltaShort, e.splitCost = 0, 0, false, false, 0
	e.src, e.tail, e.pos, e.chunkPos, e.rep, e.deltaDiv = workSrc, nil, dictLen, dictLen, 1, deltaDiv
	e.limit = n - max(simdMinSaving, save)
	e.have = [len(e.have)]bool{}
	e.dictTables = false
}

// prepareTables seeds e.cur and e.have from d.tables when d carries pre-trained
// entropy tables. Steady-state calls with the same *Dict whose previous block
// only used Mode 1 (simdCurrent) perform zero simdTable copies.
func (enc *DictEncoder) prepareTables(d *Dict) {
	e := &enc.simd
	if d.tables == nil {
		e.dictTables = false
		enc.tabDict = nil
		return
	}
	e.dictTables = true
	if enc.tabDict != d {
		for k := range dictNumStreams {
			if d.tables.have[k] {
				e.cur[k] = d.tables.tab[k]
			}
		}
		e.curDirty = 0
		enc.tabDict = d
	} else if e.curDirty != 0 {
		for k := range dictNumStreams {
			if e.curDirty&(1<<k) != 0 && d.tables.have[k] {
				e.cur[k] = d.tables.tab[k]
			}
		}
		e.curDirty = 0
	}
	e.have = d.tables.have
}

// parseSuperFastDict parses workSrc[dictLen:] using the LevelSuperFastSIMD
// 13-bit hash8 table pre-seeded with d.content.
func (enc *DictEncoder) parseSuperFastDict(src []byte, dictLen int, d *Dict) {
	const (
		tableBits = 13
		skipLog   = 5
	)
	tmpl := d.initSuperFastTable()
	if enc.sfTab == nil {
		enc.sfTab = new([1 << tableBits]uint32)
	}
	table := enc.sfTab
	if enc.sfDict != d || enc.sfDirtyFull {
		*table = *tmpl
		enc.sfDict = d
		enc.sfDirtyFull = false
		enc.sfDirty = enc.sfDirty[:0]
	} else if len(enc.sfDirty) > 0 {
		for _, h := range enc.sfDirty {
			table[h] = tmpl[h]
		}
		enc.sfDirty = enc.sfDirty[:0]
	}

	srcLen := len(src) - dictLen
	trackDirty := srcLen <= dictSFDirtyMaxSrc
	if trackDirty {
		if cap(enc.sfDirty) < dictSFDirtyCap {
			enc.sfDirty = make([]uint32, 0, dictSFDirtyCap)
		}
	} else {
		enc.sfDirtyFull = true
	}
	dirty := enc.sfDirty[:0]
	recordDirty := func(h uint32) {
		if trackDirty {
			if len(dirty) < cap(dirty) {
				dirty = append(dirty, h)
			} else {
				enc.sfDirtyFull = true
				trackDirty = false
			}
		}
	}

	e := &enc.simd
	sLimit := len(src) - inputMargin
	nextEmit := dictLen
	s := dictLen
	cv := load64(src, s)
	repeat := 1

	for {
		candidate := 0
		for {
			nextS := s + (s-nextEmit)>>skipLog + 5
			if nextS > sLimit {
				goto emitRemainder
			}
			hash0 := hash8(cv, tableBits)
			cv1 := load64(src, s+1)
			hash1 := hash8(cv1, tableBits)
			raw0 := table[hash0]
			raw1 := table[hash1]
			table[hash0] = uint32(s + 1)
			table[hash1] = uint32(s + 2)
			recordDirty(hash0)
			recordDirty(hash1)
			cv2 := load64(src, s+2)
			hash2 := hash8(cv2, tableBits)

			const checkRep = 1
			if uint32(cv1) == load32(src, s-repeat+checkRep) {
				base := s + checkRep
				for i := base - repeat; base > nextEmit && i > 0 && load8(src, i-1) == load8(src, base-1); {
					i--
					base--
				}
				cand := s - repeat + 4 + checkRep
				s += 4 + checkRep
				for s <= sLimit {
					if diff := load64(src, s) ^ load64(src, cand); diff != 0 {
						s += bits.TrailingZeros64(diff) >> 3
						break
					}
					s += 8
					cand += 8
				}
				if e.fast(src, nextEmit, base, s, repeat) {
					e.putLits(src, nextEmit, base-nextEmit)
					if e.putMatch(1|e.putLL(base-nextEmit), repeat, s-base) {
						e.endChunk()
					}
				} else {
					e.emitRepeatLits(src[nextEmit:base], s-base)
					repeat = e.rep
				}
				nextEmit = s
				if s >= sLimit {
					goto emitRemainder
				}
				cv = load64(src, s)
				continue
			}

			if raw0 != 0 && cv == load64(src, int(raw0)-1) {
				candidate = int(raw0) - 1
				break
			}
			raw2 := table[hash2]
			if raw1 != 0 && cv1 == load64(src, int(raw1)-1) {
				table[hash2] = uint32(s + 3)
				recordDirty(hash2)
				candidate = int(raw1) - 1
				s++
				break
			}
			table[hash2] = uint32(s + 3)
			recordDirty(hash2)
			if raw2 != 0 && cv2 == load64(src, int(raw2)-1) {
				candidate = int(raw2) - 1
				s += 2
				break
			}
			cv = load64(src, nextS)
			s = nextS
		}

		base := s
		repeat = base - candidate
		s += 8
		candidate += 8
		for s <= len(src)-8 {
			if diff := load64(src, s) ^ load64(src, candidate); diff != 0 {
				s += bits.TrailingZeros64(diff) >> 3
				break
			}
			s += 8
			candidate += 8
		}
		if e.fast(src, nextEmit, base, s, repeat) {
			e.putBits(e.putOffset(repeat))
			e.putLits(src, nextEmit, base-nextEmit)
			if e.putMatch(e.putLL(base-nextEmit), repeat, s-base) {
				e.endChunk()
			}
		} else {
			e.emitCopyLits(src[nextEmit:base], repeat, s-base)
			repeat = e.rep
		}

		for {
			nextEmit = s
			if s >= sLimit {
				goto emitRemainder
			}
			x := load64(src, s-2)
			m2Hash := hash8(x, tableBits)
			x = load64(src, s)
			currHash := hash8(x, tableBits)
			raw := table[currHash]
			table[m2Hash] = uint32(s - 1)
			table[currHash] = uint32(s + 1)
			recordDirty(m2Hash)
			recordDirty(currHash)
			if raw == 0 || x != load64(src, int(raw)-1) {
				cv = load64(src, s+1)
				s++
				break
			}
			candidate = int(raw) - 1
			repeat = s - candidate
			base = s
			s += 8
			candidate += 8
			for s <= len(src)-8 {
				if diff := load64(src, s) ^ load64(src, candidate); diff != 0 {
					s += bits.TrailingZeros64(diff) >> 3
					break
				}
				s += 8
				candidate += 8
			}
			if e.oneOp(repeat, s-base) {
				e.putBits(e.putOffset(repeat))
				if e.putMatch(0, repeat, s-base) {
					e.endChunk()
				}
			} else {
				e.emitCopy(repeat, s-base)
				repeat = e.rep
			}
		}
	}

emitRemainder:
	enc.sfDirty = dirty
	if nextEmit < len(src) {
		e.emitLiterals(src[nextEmit:])
	}
}

// parseFastestDict parses workSrc[dictLen:] using the LevelFastestSIMD
// 15-bit hash6 table pre-seeded with d.content.
func (enc *DictEncoder) parseFastestDict(src []byte, dictLen int, d *Dict) {
	const (
		tableBits = 15
		skipLog   = 6
	)
	tmpl := d.initFastestTable()
	if enc.fastTab == nil {
		enc.fastTab = new([1 << tableBits]uint32)
	}
	table := enc.fastTab
	if enc.fastDict != d || enc.fastDirtyFull {
		*table = *tmpl
		enc.fastDict = d
		enc.fastDirtyFull = false
		enc.fastDirty = enc.fastDirty[:0]
	} else if len(enc.fastDirty) > 0 {
		for _, h := range enc.fastDirty {
			table[h] = tmpl[h]
		}
		enc.fastDirty = enc.fastDirty[:0]
	}

	srcLen := len(src) - dictLen
	trackDirty := srcLen <= dictFastDirtyMaxSrc
	if trackDirty {
		if cap(enc.fastDirty) < dictFastDirtyCap {
			enc.fastDirty = make([]uint32, 0, dictFastDirtyCap)
		}
	} else {
		enc.fastDirtyFull = true
	}
	dirty := enc.fastDirty[:0]
	recordDirty := func(h uint32) {
		if trackDirty {
			if len(dirty) < cap(dirty) {
				dirty = append(dirty, h)
			} else {
				enc.fastDirtyFull = true
				trackDirty = false
			}
		}
	}

	e := &enc.simd
	sLimit := len(src) - inputMargin
	nextEmit := dictLen
	s := dictLen
	cv := load64(src, s)
	repeat := 1

	for {
		candidate := 0
		for {
			nextS := s + (s-nextEmit)>>skipLog + 4
			if nextS > sLimit {
				goto emitRemainder
			}
			hash0 := hash6(cv, tableBits)
			hash1 := hash6(cv>>8, tableBits)
			raw0 := table[hash0]
			raw1 := table[hash1]
			table[hash0] = uint32(s + 1)
			table[hash1] = uint32(s + 2)
			recordDirty(hash0)
			recordDirty(hash1)
			hash2 := hash6(cv>>16, tableBits)

			const checkRep = 1
			if uint32(cv>>(checkRep*8)) == load32(src, s-repeat+checkRep) {
				base := s + checkRep
				for i := base - repeat; base > nextEmit && i > 0 && load8(src, i-1) == load8(src, base-1); {
					i--
					base--
				}
				cand := s - repeat + 4 + checkRep
				s += 4 + checkRep
				for s <= sLimit {
					if diff := load64(src, s) ^ load64(src, cand); diff != 0 {
						s += bits.TrailingZeros64(diff) >> 3
						break
					}
					s += 8
					cand += 8
				}
				if e.fast(src, nextEmit, base, s, repeat) {
					e.putLits(src, nextEmit, base-nextEmit)
					if e.putMatch(1|e.putLL(base-nextEmit), repeat, s-base) {
						e.endChunk()
					}
				} else {
					e.emitRepeatLits(src[nextEmit:base], s-base)
					repeat = e.rep
				}
				nextEmit = s
				if s >= sLimit {
					goto emitRemainder
				}
				cv = load64(src, s)
				continue
			}

			if raw0 != 0 && uint32(cv) == load32(src, int(raw0)-1) {
				candidate = int(raw0) - 1
				break
			}
			raw2 := table[hash2]
			if raw1 != 0 && uint32(cv>>8) == load32(src, int(raw1)-1) {
				table[hash2] = uint32(s + 3)
				recordDirty(hash2)
				candidate = int(raw1) - 1
				s++
				break
			}
			table[hash2] = uint32(s + 3)
			recordDirty(hash2)
			if raw2 != 0 && uint32(cv>>16) == load32(src, int(raw2)-1) {
				candidate = int(raw2) - 1
				s += 2
				break
			}
			cv = load64(src, nextS)
			s = nextS
		}

		for candidate > 0 && s > nextEmit && load8(src, candidate-1) == load8(src, s-1) {
			candidate--
			s--
		}
		base := s
		repeat = base - candidate
		s += 4
		candidate += 4
		for s <= len(src)-8 {
			if diff := load64(src, s) ^ load64(src, candidate); diff != 0 {
				s += bits.TrailingZeros64(diff) >> 3
				break
			}
			s += 8
			candidate += 8
		}
		if e.fast(src, nextEmit, base, s, repeat) {
			e.putBits(e.putOffset(repeat))
			e.putLits(src, nextEmit, base-nextEmit)
			if e.putMatch(e.putLL(base-nextEmit), repeat, s-base) {
				e.endChunk()
			}
		} else {
			e.emitCopyLits(src[nextEmit:base], repeat, s-base)
			repeat = e.rep
		}

		for {
			nextEmit = s
			if s >= sLimit {
				goto emitRemainder
			}
			x := load64(src, s-2)
			m2Hash := hash6(x, tableBits)
			x >>= 16
			currHash := hash6(x, tableBits)
			raw := table[currHash]
			table[m2Hash] = uint32(s - 1)
			table[currHash] = uint32(s + 1)
			recordDirty(m2Hash)
			recordDirty(currHash)
			if raw == 0 || uint32(x) != load32(src, int(raw)-1) {
				cv = load64(src, s+1)
				s++
				break
			}
			candidate = int(raw) - 1
			repeat = s - candidate
			base = s
			s += 4
			candidate += 4
			for s <= len(src)-8 {
				if diff := load64(src, s) ^ load64(src, candidate); diff != 0 {
					s += bits.TrailingZeros64(diff) >> 3
					break
				}
				s += 8
				candidate += 8
			}
			if e.oneOp(repeat, s-base) {
				e.putBits(e.putOffset(repeat))
				if e.putMatch(0, repeat, s-base) {
					e.endChunk()
				}
			} else {
				e.emitCopy(repeat, s-base)
				repeat = e.rep
			}
		}
	}

emitRemainder:
	enc.fastDirty = dirty
	if nextEmit < len(src) {
		e.emitLiterals(src[nextEmit:])
	}
}

// parseBalancedDict parses workSrc[dictLen:] using the LevelBalancedSIMD
// dual hash tables (17-bit hash7 long + 14-bit hash4 short) pre-seeded with d.content.
func (enc *DictEncoder) parseBalancedDict(src []byte, dictLen int, d *Dict) {
	const (
		lTableBits = 17
		sTableBits = 14
	)
	tmplL, tmplS := d.initBalancedTables()
	if enc.balLTab == nil {
		enc.balLTab = new([1 << lTableBits]uint32)
	}
	if enc.balSTab == nil {
		enc.balSTab = new([1 << sTableBits]uint32)
	}
	lTable, sTable := enc.balLTab, enc.balSTab
	if enc.balDict != d || enc.balDirtyFull {
		*lTable = *tmplL
		*sTable = *tmplS
		enc.balDict = d
		enc.balDirtyFull = false
		enc.balLDirty = enc.balLDirty[:0]
		enc.balSDirty = enc.balSDirty[:0]
	} else {
		if len(enc.balLDirty) > 0 {
			for _, h := range enc.balLDirty {
				lTable[h] = tmplL[h]
			}
			enc.balLDirty = enc.balLDirty[:0]
		}
		if len(enc.balSDirty) > 0 {
			for _, h := range enc.balSDirty {
				sTable[h] = tmplS[h]
			}
			enc.balSDirty = enc.balSDirty[:0]
		}
	}

	srcLen := len(src) - dictLen
	trackDirty := srcLen <= dictBalDirtyMaxSrc
	if trackDirty {
		if cap(enc.balLDirty) < dictBalDirtyCap {
			enc.balLDirty = make([]uint32, 0, dictBalDirtyCap)
		}
		if cap(enc.balSDirty) < dictBalDirtyCap {
			enc.balSDirty = make([]uint32, 0, dictBalDirtyCap)
		}
	} else {
		enc.balDirtyFull = true
	}
	lDirty, sDirty := enc.balLDirty[:0], enc.balSDirty[:0]
	recordL := func(h uint32) {
		if trackDirty {
			if len(lDirty) < cap(lDirty) {
				lDirty = append(lDirty, h)
			} else {
				enc.balDirtyFull = true
				trackDirty = false
			}
		}
	}
	recordS := func(h uint32) {
		if trackDirty {
			if len(sDirty) < cap(sDirty) {
				sDirty = append(sDirty, h)
			} else {
				enc.balDirtyFull = true
				trackDirty = false
			}
		}
	}

	e := &enc.simd
	sLimit := len(src) - inputMargin
	nextEmit := dictLen
	s := dictLen
	cv := load64(src, s)
	repeat := 1
	maxOff := simdBetterMaxOff(len(src))

	for {
		candidateL := 0
		nextS := 0
		base, offset, length, rep := 0, 0, 0, false
		for {
			nextS = s + min(100, (s-nextEmit)>>7+1)
			if nextS > sLimit {
				goto emitRemainder
			}
			hashL := hash7(cv, lTableBits)
			hashS := hash4(cv, sTableBits)
			rawL := lTable[hashL]
			rawS := sTable[hashS]
			lTable[hashL] = uint32(s + 1)
			sTable[hashS] = uint32(s + 1)
			recordL(hashL)
			recordS(hashS)

			var valLong uint64
			if rawL != 0 {
				candidateL = int(rawL) - 1
				valLong = load64(src, candidateL)
				if cv == valLong {
					break
				}
			}

			const checkRep = 1
			const wantRepeatBytes = 4
			const repeatMask = ((1 << (wantRepeatBytes * 8)) - 1) << (8 * checkRep)
			if cv&repeatMask == load64(src, s-repeat)&repeatMask {
				base = s + checkRep
				for i := base - repeat; base > nextEmit && i > 0 && load8(src, i-1) == load8(src, base-1); {
					i--
					base--
				}
				offset, length, rep = repeat, matchAt(src, base, base-repeat), true
				break
			}

			if rawL != 0 && uint32(cv) == uint32(valLong) {
				break
			}
			if rawS != 0 {
				candidateS := int(rawS) - 1
				if uint32(cv) == load32(src, candidateS) {
					hashL = hash7(cv>>8, lTableBits)
					rawL2 := lTable[hashL]
					lTable[hashL] = uint32(s + 2)
					recordL(hashL)
					if rawL2 != 0 && uint32(cv>>8) == load32(src, int(rawL2)-1) {
						candidateL = int(rawL2) - 1
						s++
						break
					}
					candidateL = candidateS
					break
				}
			}
			cv = load64(src, nextS)
			s = nextS
		}

		if !rep {
			for candidateL > 0 && s > nextEmit && load8(src, candidateL-1) == load8(src, s-1) {
				candidateL--
				s--
			}
			base = s
			offset = base - candidateL
			length = matchAt(src, base, candidateL)
			if length <= 5 && offset > maxOff[length&1] && repeat != offset {
				s = nextS + 1
				if s >= sLimit {
					goto emitRemainder
				}
				cv = load64(src, s)
				continue
			}
		}

		if length == simdMaxLen+1 {
			length--
		}
		if !e.fast(src, nextEmit, base, base+length, offset) {
			if rep {
				e.emitRepeatLits(src[nextEmit:base], length)
			} else {
				e.emitCopyLits(src[nextEmit:base], offset, length)
			}
		} else if rep {
			e.putLits(src, nextEmit, base-nextEmit)
			if e.putMatch(1|e.putLL(base-nextEmit), offset, length) {
				e.endChunk()
			}
		} else {
			e.putBits(e.putOffset(offset))
			e.putLits(src, nextEmit, base-nextEmit)
			if e.putMatch(e.putLL(base-nextEmit), offset, length) {
				e.endChunk()
			}
		}
		repeat = e.rep
		s = base + length
		nextEmit = s
		if s >= sLimit {
			goto emitRemainder
		}

		if rep {
			index0 := base + 1
			index1 := s - 2
			for index0 < index1 {
				cv0 := load64(src, index0)
				cv1 := load64(src, index1)
				hl0 := hash7(cv0, lTableBits)
				hs0 := hash4(cv0>>8, sTableBits)
				hl1 := hash7(cv1, lTableBits)
				hs1 := hash4(cv1>>8, sTableBits)
				lTable[hl0] = uint32(index0 + 1)
				sTable[hs0] = uint32(index0 + 2)
				lTable[hl1] = uint32(index1 + 1)
				sTable[hs1] = uint32(index1 + 2)
				recordL(hl0)
				recordS(hs0)
				recordL(hl1)
				recordS(hs1)
				index0 += 2
				index1 -= 2
			}
			cv = load64(src, s)
			continue
		}

		index0 := base + 1
		index1 := s - 2
		cv0 := load64(src, index0)
		cv1 := load64(src, index1)
		hl0 := hash7(cv0, lTableBits)
		hs0 := hash4(cv0>>8, sTableBits)
		hl1 := hash7(cv1, lTableBits)
		hs1 := hash4(cv1>>8, sTableBits)
		lTable[hl0] = uint32(index0 + 1)
		sTable[hs0] = uint32(index0 + 2)
		lTable[hl1] = uint32(index1 + 1)
		sTable[hs1] = uint32(index1 + 2)
		recordL(hl0)
		recordS(hs0)
		recordL(hl1)
		recordS(hs1)
		index0++
		index1--
		cv = load64(src, s)

		index2 := (index0 + index1 + 1) >> 1
		for index2 < index1 {
			h0 := hash7(load64(src, index0), lTableBits)
			h2 := hash7(load64(src, index2), lTableBits)
			lTable[h0] = uint32(index0 + 1)
			lTable[h2] = uint32(index2 + 1)
			recordL(h0)
			recordL(h2)
			index0 += 2
			index2 += 2
		}
	}

emitRemainder:
	enc.balLDirty = lDirty
	enc.balSDirty = sDirty
	if nextEmit < len(src) {
		e.emitLiterals(src[nextEmit:])
	}
}

// parseSmallestDict parses workSrc[dictLen:] using the LevelSmallestSIMD
// 2-way long (hash8) and short (hash4) tables pre-seeded with d.content.
func (enc *DictEncoder) parseSmallestDict(src []byte, dictLen int, d *Dict) {
	const (
		lTableBits = bestLTableBits
		sTableBits = bestSTableBits
		margin     = 8 + 2
		escapeBits = 6 * 16
		lowbitMask = 0xffffffff
		maxSkip    = 64
	)

	tmplL, tmplS := d.initSmallestTables()
	if enc.smLTab == nil {
		enc.smLTab = new([1 << lTableBits]uint64)
	}
	if enc.smSTab == nil {
		enc.smSTab = new([1 << sTableBits]uint64)
	}
	lTable, sTable := enc.smLTab, enc.smSTab
	if enc.smDict != d || enc.smDirtyFull {
		*lTable = *tmplL
		*sTable = *tmplS
		enc.smDict = d
		enc.smDirtyFull = false
		enc.smLDirty = enc.smLDirty[:0]
		enc.smSDirty = enc.smSDirty[:0]
	} else {
		if len(enc.smLDirty) > 0 {
			for _, h := range enc.smLDirty {
				lTable[h] = tmplL[h]
			}
			enc.smLDirty = enc.smLDirty[:0]
		}
		if len(enc.smSDirty) > 0 {
			for _, h := range enc.smSDirty {
				sTable[h] = tmplS[h]
			}
			enc.smSDirty = enc.smSDirty[:0]
		}
	}

	srcLen := len(src) - dictLen
	trackDirty := srcLen <= dictSmDirtyMaxSrc
	if trackDirty {
		if cap(enc.smLDirty) < dictSmDirtyCap {
			enc.smLDirty = make([]uint32, 0, dictSmDirtyCap)
		}
		if cap(enc.smSDirty) < dictSmDirtyCap {
			enc.smSDirty = make([]uint32, 0, dictSmDirtyCap)
		}
	} else {
		enc.smDirtyFull = true
	}
	lDirty, sDirty := enc.smLDirty[:0], enc.smSDirty[:0]
	recordL := func(h uint32) {
		if trackDirty {
			if len(lDirty) < cap(lDirty) {
				lDirty = append(lDirty, h)
			} else {
				enc.smDirtyFull = true
				trackDirty = false
			}
		}
	}
	recordS := func(h uint32) {
		if trackDirty {
			if len(sDirty) < cap(sDirty) {
				sDirty = append(sDirty, h)
			} else {
				enc.smDirtyFull = true
				trackDirty = false
			}
		}
	}

	e := &enc.simd
	tokenBits, symbolBits, llBits := 4*16, 7*16, 0
	if srcLen <= 2<<10 {
		tokenBits, symbolBits, llBits = 7*16, 8*16, 6*16
	}
	litBits := 8 * 16
	if n := e.litBits(src[dictLen:]); n+simdBlockBits+e.tableBits() < 8*srcLen {
		litBits = 16 * n / srcLen
	}

	sLimit := len(src) - margin
	nextEmit := dictLen
	s := dictLen
	repeat := 1
	cv := load64(src, s)

	getCur := func(x uint64) int {
		return int(x & lowbitMask)
	}
	getPrev := func(x uint64) int {
		return int(x >> 32)
	}

	type match struct {
		offset  int
		s       int
		length  int
		score   int
		rep     bool
		nextrep bool
	}
	var best match

	extend := func(offset, s, n int, rep bool) {
		mOffset, mS, end := offset, s, offset+n
		s += n
		for s < len(src) {
			if len(src)-s < 8 {
				if src[s] == src[end] {
					end++
					s++
					continue
				}
				break
			}
			if diff := load64(src, s) ^ load64(src, end); diff != 0 {
				end += bits.TrailingZeros64(diff) >> 3
				break
			}
			s += 8
			end += 8
		}
		for mS > nextEmit && mOffset > 0 {
			if src[mOffset-1] != src[mS-1] {
				break
			}
			mS--
			mOffset--
		}
		length := end - mOffset

		score := litBits*(length-mS) - tokenBits
		if mS-nextEmit > simdMaxLen {
			score -= escapeBits
		}
		if mS > nextEmit {
			score -= llBits
		}
		dist := mS - mOffset
		if !rep {
			score -= symbolBits + 16*max(bits.Len(uint(dist))-4, 0)
		}
		switch {
		case simdSplitCost && e.noOverlap && dist < length && dist < simdMaxLen:
			for o, c := dist, dist; c < length && o < simdMaxLen; c += o {
				if length-c > o {
					o *= 2
					score -= symbolBits
				}
				score -= tokenBits
			}
		case dist < simdMaxLen:
			score -= tokenBits * ((length - 1) / simdMaxLen)
		case length > simdMaxLen:
			score -= escapeBits
		}
		if !rep && score <= -litBits*mS {
			return
		}
		nextrep := false
		if mS+length < sLimit {
			const checkoff = 1
			nextrep = load32(src, mS+length+checkoff) == load32(src, mOffset+length+checkoff)
		}

		if best.length != 0 {
			if best.score != score {
				if best.score > score {
					return
				}
			} else if best.s != mS {
				if best.s < mS {
					return
				}
			} else if best.nextrep != nextrep {
				if best.nextrep {
					return
				}
			} else if best.offset > mOffset {
				return
			}
		}
		best.offset, best.s, best.length, best.score, best.rep, best.nextrep = mOffset, mS, length, score, rep, nextrep
	}

	matchAt0 := func(offset, s int, first uint32) {
		if s > offset && (best.length == 0 || best.s-best.offset != s-offset) && load32(src, offset) == first {
			extend(offset, s, 4, false)
		}
	}
	matchAt := func(raw, s int, first uint32) {
		if raw != 0 {
			matchAt0(raw-1, s, first)
		}
	}
	matchAtRepeat := func(offset, s int, first uint32) {
		const checkbytes = 3
		const mask = 1<<(8*checkbytes) - 1
		if !best.rep && load32(src, offset)&mask == first&mask {
			extend(offset, s, checkbytes, true)
		}
	}

	for {
		best = match{}
		for {
			nextS := (s-nextEmit)>>8 + 1
			if nextS > maxSkip {
				nextS = s + maxSkip
			} else {
				nextS += s
			}
			if nextS > sLimit {
				goto emitRemainder
			}
			hashL := hash8(cv, lTableBits)
			hashS := hash4(cv, sTableBits)
			candidateL := lTable[hashL]
			candidateS := sTable[hashS]

			matchAt(getCur(candidateL), s, uint32(cv))
			matchAt(getPrev(candidateL), s, uint32(cv))
			matchAt(getCur(candidateS), s, uint32(cv))
			matchAt(getPrev(candidateS), s, uint32(cv))
			matchAtRepeat(s-repeat, s, uint32(cv))
			matchAtRepeat(s-repeat+1, s+1, uint32(cv>>8))

			if best.length > 0 {
				hashS := hash4(cv>>8, sTableBits)
				nextShort := sTable[hashS]
				sFwd := s + 1
				cv := load64(src, sFwd)
				hashL := hash8(cv, lTableBits)
				nextLong := lTable[hashL]
				matchAt(getCur(nextShort), sFwd, uint32(cv))
				matchAt(getPrev(nextShort), sFwd, uint32(cv))
				matchAt(getCur(nextLong), sFwd, uint32(cv))
				matchAt(getPrev(nextLong), sFwd, uint32(cv))

				sFwd++
				cv = load64(src, sFwd)
				hashL = hash8(cv, lTableBits)
				nextLong = lTable[hashL]

				matchAtRepeat(sFwd-repeat, sFwd, uint32(cv))
				hashS = hash4(cv, sTableBits)
				nextShort = sTable[hashS]
				matchAt(getCur(nextShort), sFwd, uint32(cv))
				matchAt(getPrev(nextShort), sFwd, uint32(cv))
				matchAt(getCur(nextLong), sFwd, uint32(cv))
				matchAt(getPrev(nextLong), sFwd, uint32(cv))

				const skipBeginning = 2
				const skipEnd = 1
				if sAt := best.s + best.length - skipEnd; sAt < sLimit {
					sBack := best.s + skipBeginning - skipEnd
					backL := best.length - skipBeginning
					cv = load64(src, sBack)

					next := lTable[hash8(load64(src, sAt), lTableBits)]
					if cur := getCur(next); cur != 0 {
						if checkAt := cur - 1 - backL; checkAt >= 0 {
							matchAt0(checkAt, sBack, uint32(cv))
						}
					}
					if prev := getPrev(next); prev != 0 {
						if checkAt := prev - 1 - backL; checkAt >= 0 {
							matchAt0(checkAt, sBack, uint32(cv))
						}
					}
					next = sTable[hash4(load64(src, sAt), sTableBits)]
					if cur := getCur(next); cur != 0 {
						if checkAt := cur - 1 - backL; checkAt >= 0 {
							matchAt0(checkAt, sBack, uint32(cv))
						}
					}
					if prev := getPrev(next); prev != 0 {
						if checkAt := prev - 1 - backL; checkAt >= 0 {
							matchAt0(checkAt, sBack, uint32(cv))
						}
					}
				}
			}

			lTable[hashL] = uint64(s+1) | candidateL<<32
			sTable[hashS] = uint64(s+1) | candidateS<<32
			recordL(hashL)
			recordS(hashS)

			if best.length > 0 {
				break
			}

			cv = load64(src, nextS)
			s = nextS
		}
		startIdx := s + 1
		s = best.s
		base := s
		offset := s - best.offset
		s += best.length
		n := best.length
		if offset < simdMaxLen && n > 2*simdMaxLen {
			n = simdMaxLen
		}
		if best.rep {
			e.emitRepeatLits(src[nextEmit:base], n)
		} else {
			e.emitCopyLits(src[nextEmit:base], offset, n)
		}
		if n < best.length {
			offset *= (simdMaxLen + offset - 1) / offset
			e.emitCopy(offset, best.length-n)
		}
		repeat = e.rep

		nextEmit = s
		if s >= sLimit {
			goto emitRemainder
		}
		for i := startIdx; i < s; i++ {
			cv0 := load64(src, i)
			long0 := hash8(cv0, lTableBits)
			short0 := hash4(cv0, sTableBits)
			lTable[long0] = uint64(i+1) | lTable[long0]<<32
			sTable[short0] = uint64(i+1) | sTable[short0]<<32
			recordL(long0)
			recordS(short0)
		}
		cv = load64(src, s)
	}

emitRemainder:
	enc.smLDirty = lDirty
	enc.smSDirty = sDirty
	if nextEmit < len(src) {
		e.emitLiterals(src[nextEmit:])
	}
}
