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
	"math"
	"sync"

	"github.com/minio/minlz/internal/race"
	"github.com/zeebo/xxh3"
)

// DictDecoder decodes dictionary-compressed SIMD blocks while reusing its
// internal working buffers and prefix dictionary cache across calls.
//
// A DictDecoder is not safe for concurrent use by multiple goroutines.
// Multiple goroutines may each hold their own DictDecoder while sharing the
// same immutable *Dict.
type DictDecoder struct {
	simd     simdDecoder
	dictBuf  []byte
	histDict *Dict
	tabDict  *Dict
}

// NewDictDecoder returns a reusable DictDecoder.
func NewDictDecoder() *DictDecoder {
	return &DictDecoder{}
}

var dictDecoderPool sync.Pool

// DecodeDict returns the decoded form of src using prefix dictionary d.
// If d is nil, DecodeDict delegates to Decode.
//
// The returned slice may be a sub-slice of dst if dst has enough capacity to
// hold the decoded block. Otherwise a newly allocated slice is returned.
// The dst and src slices must not overlap.
func DecodeDict(dst, src []byte, d *Dict) ([]byte, error) {
	if d == nil {
		return Decode(dst, src)
	}
	dec, _ := dictDecoderPool.Get().(*DictDecoder)
	if dec == nil {
		dec = NewDictDecoder()
	}
	out, err := dec.Decode(dst, src, d)
	dictDecoderPool.Put(dec)
	return out, err
}

// Decode decodes src into dst using prefix dictionary d, reusing internal
// buffers and skipping the dictionary copy when d matches the previous call.
// If d is nil, Decode delegates to Decode(dst, src).
//
// Steady-state calls with a caller-provided dst of sufficient capacity perform
// zero heap allocations. The dst and src slices must not overlap.
func (dec *DictDecoder) Decode(dst, src []byte, d *Dict) ([]byte, error) {
	if d == nil {
		return Decode(dst, src)
	}
	isMLZ, lits, simd, block, dLen, err := isMinLZ(src)
	if err != nil {
		return nil, err
	}
	if lits {
		if cap(dst) < len(block) {
			dst = make([]byte, len(block))
		} else {
			dst = dst[:len(block)]
		}
		copy(dst, block)
		return dst, nil
	}
	if !isMLZ {
		return nil, ErrCorrupt
	}
	if !simd {
		return nil, ErrUnsupported
	}

	dictLen := len(d.content)
	need := dictLen + dLen + simdSlack
	if cap(dec.dictBuf) < need {
		buf := make([]byte, need)
		copy(buf[:dictLen], d.content)
		dec.dictBuf = buf
		dec.histDict = d
	} else if dec.histDict != d {
		dec.dictBuf = dec.dictBuf[:need]
		copy(dec.dictBuf[:dictLen], d.content)
		dec.histDict = d
	} else {
		dec.dictBuf = dec.dictBuf[:need]
	}

	work := dec.dictBuf[:dictLen+dLen]
	race.ReadSlice(block)
	race.WriteSlice(work[dictLen:])

	dec.prepareTables(d)
	ok := dec.simd.decodeDict(work, dictLen, block, nil, d.tables)
	// Never retain caller's input slice across calls.
	dec.simd.litSec = nil
	if !ok {
		// Clear only the output region; keep the cached dictionary prefix intact.
		clear(work[dictLen:])
		return nil, ErrCorrupt
	}

	if dLen <= cap(dst) {
		dst = dst[:dLen]
	} else {
		dst = make([]byte, dLen)
	}
	copy(dst, work[dictLen:])
	return dst, nil
}

// prepareTables seeds s.tab from d.tables with zero SetLengths calls.
// Steady-state calls with the same *Dict whose previous block only used Mode 1
// (simdCurrent) perform zero pivco.Table copies.
func (dec *DictDecoder) prepareTables(d *Dict) {
	if d.tables == nil {
		dec.tabDict = nil
		return
	}
	s := &dec.simd
	if dec.tabDict != d {
		for k := range dictNumStreams {
			if d.tables.have[k] {
				s.tab[k] = d.tables.tab[k].t
			}
		}
		s.tabDirty = 0
		dec.tabDict = d
		return
	}
	if s.tabDirty != 0 {
		for k := range dictNumStreams {
			if s.tabDirty&(1<<k) != 0 && d.tables.have[k] {
				s.tab[k] = d.tables.tab[k].t
			}
		}
		s.tabDirty = 0
	}
}

// decodeDict decodes a SIMD block into dst[dictLen:], where dst[:dictLen]
// contains the prefix dictionary. When tables is non-nil, s.tab must already
// be seeded via prepareTables and s.have is restored from tables.have.
// It adds the decoded bytes to h unless h is nil.
func (s *simdDecoder) decodeDict(dst []byte, dictLen int, block []byte, h *xxh3.Hasher, tables *simdDictTables) bool {
	limit := min(1024<<(block[0]&7), simdMaxChunk)
	body := block[1:]
	lz, n := rvarint(body)
	if n == 0 || lz > uint64(len(body)-n) {
		return false
	}
	decodedSize := len(dst) - dictLen
	lr, ok := s.literals(body[lz:len(body)-n], decodedSize)
	if !ok {
		return false
	}
	if tables != nil {
		s.have = tables.have
	}
	st := [4]int{dictLen, 0, 1, 0}
	if lz > 0 && !s.ops(dst, body, int(lz), limit, &st, &lr, h, dictLen) {
		return false
	}
	if len(lr.recs) > 0 && !s.fill(&lr, 0, math.MaxInt, decodedSize) {
		return false
	}
	d, l, nLits := st[0], st[1], len(s.lits)
	if lr.pos != lr.end || d+nLits-l != len(dst) {
		return false
	}
	if nLits > l {
		s.copyStored(l, nLits)
		copy(dst[d:], s.lits[l:nLits])
	}
	if h != nil {
		h.Write(dst[d:])
	}
	return true
}
