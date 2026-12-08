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
	"github.com/minio/minlz/internal/pivco"
)

const (
	// dictNumStreams is the number of entropy-coded SIMD streams (simdTok..simdLits).
	dictNumStreams = simdLits + 1

	// dictTablesMask is the valid bitmask for the 1-byte stream presence header.
	dictTablesMask = (1 << dictNumStreams) - 1

	// maxDictTrainBytes caps the total sample bytes parsed during BuildDict
	// table training so training stays fast on very large corpora.
	maxDictTrainBytes = 4 << 20

	// maxDictTrainChunk bounds each chunk parsed during training so a single
	// parse never fills simdChunkOps (32768) and flushes streams via endChunk.
	maxDictTrainChunk = 16 << 10
)

// simdDictTables holds immutable pre-trained Pivco Huffman tables for up to
// all 5 SIMD streams (simdTok, simdLL, simdOffc, simdEsc, simdLits).
// Both encoders (via tab[k]) and decoders (via tab[k].t) share these tables
// read-only without rebuilding via SetLengths.
type simdDictTables struct {
	have [dictNumStreams]bool
	tab  [dictNumStreams]simdTable
}

// dictStreamRange returns the inclusive [lo, hi] valid symbol range for stream k.
func dictStreamRange(k int) (lo, hi int) {
	hi = 2*simdCodeBytes[k] - 1
	if k == simdLL || k == simdOffc {
		lo = 1
	}
	return lo, hi
}

// dictTablesEncodedLen returns the serialized byte length of tables, or 0 if nil.
func dictTablesEncodedLen(tables *simdDictTables) int {
	if tables == nil {
		return 0
	}
	n := 0
	for k := range dictNumStreams {
		if tables.have[k] {
			n += simdCodeBytes[k]
		}
	}
	if n == 0 {
		return 0
	}
	return 1 + n
}

// appendDictTables serializes optional pre-trained SIMD tables onto dst.
// Format: 1-byte present bitmask (bits 0..4 for simdTok..simdLits), followed
// for each present stream k by simdCodeBytes[k] nibble-packed 4-bit code lengths
// (identical to SPEC_SIMD.md §2.3 simdCodeLens).
func appendDictTables(dst []byte, tables *simdDictTables) []byte {
	if tables == nil {
		return dst
	}
	var mask byte
	for k := range dictNumStreams {
		if tables.have[k] {
			mask |= 1 << k
		}
	}
	if mask == 0 {
		return dst
	}
	dst = append(dst, mask)
	for k := range dictNumStreams {
		if !tables.have[k] {
			continue
		}
		n := simdCodeBytes[k]
		dst = append(dst, tables.tab[k].b[:n]...)
	}
	return dst
}

// parseDictTables parses and strictly validates the serialized pre-trained
// SIMD tables payload from b, returning the immutable tables and bytes consumed.
func parseDictTables(b []byte) (*simdDictTables, int, error) {
	if len(b) < 1 {
		return nil, 0, ErrCorrupt
	}
	mask := b[0]
	if mask == 0 || mask&^dictTablesMask != 0 {
		return nil, 0, ErrCorrupt
	}

	tables := new(simdDictTables)
	pos := 1
	for k := range dictNumStreams {
		if mask&(1<<k) == 0 {
			continue
		}
		n := simdCodeBytes[k]
		if len(b)-pos < n {
			return nil, 0, ErrCorrupt
		}
		var lens [256]uint8
		for i, v := range b[pos : pos+n] {
			lens[2*i], lens[2*i+1] = v&15, v>>4
		}
		if (k == simdLL || k == simdOffc) && lens[0] != 0 {
			return nil, 0, ErrCorrupt
		}
		syms := 2 * n
		used, sum := 0, 0
		for _, l := range lens[:syms] {
			if l > pivco.MaxCodeLen {
				return nil, 0, ErrCorrupt
			}
			if l != 0 {
				used++
				sum += int(l)
			}
		}
		// pivco accepts any length 1..11 for a lone symbol; SIMD requires length 1.
		if used == 0 || (used == 1 && sum != 1) {
			return nil, 0, ErrCorrupt
		}
		if tables.tab[k].t.SetLengths(&lens) != nil {
			return nil, 0, ErrCorrupt
		}
		tables.tab[k].lens = lens
		tables.tab[k].mode = simdCodeLens
		tables.tab[k].setNibbles(lens[:syms])
		tables.have[k] = true
		pos += n
	}
	return tables, pos, nil
}

// trainDictTables runs Layer 1 prefix-LZ77 parsing over samples using prefix
// dictionary d to collect symbol histograms for all 5 SIMD streams, then builds
// smoothed, pre-compiled Pivco Huffman tables.
func trainDictTables(samples [][]byte, d *Dict) *simdDictTables {
	var totalBytes int
	for _, s := range samples {
		totalBytes += len(s)
	}
	if totalBytes == 0 {
		return nil
	}

	trainSamples := samples
	if totalBytes > maxDictTrainBytes {
		trainSamples, _ = sampleDictWindows(samples, totalBytes, maxDictTrainBytes)
	}

	enc := NewDictEncoder(LevelBalancedSIMD)
	dictLen := len(d.content)
	enc.dictSrc = make([]byte, dictLen+maxDictTrainChunk+dictSrcSlack)
	copy(enc.dictSrc[:dictLen], d.content)
	enc.histDict = d

	var hdrBuf [16]byte
	var hist [dictNumStreams][256]uint64

	for _, sample := range trainSamples {
		for off := 0; off < len(sample); off += maxDictTrainChunk {
			chunk := sample[off:min(off+maxDictTrainChunk, len(sample))]
			if len(chunk) <= inputMargin {
				for _, b := range chunk {
					hist[simdLits][b]++
				}
				continue
			}

			need := dictLen + len(chunk) + dictSrcSlack
			copy(enc.dictSrc[dictLen:dictLen+len(chunk)], chunk)
			clear(enc.dictSrc[dictLen+len(chunk) : need])
			workSrc := enc.dictSrc[:dictLen+len(chunk)]

			e := &enc.simd
			e.out = hdrBuf[:0]
			e.splitLits = false
			e.fastCode, e.litSave = 0, 0
			e.noOverlap, e.budget = false, false
			e.freeTables, e.ultraLong = false, false
			e.resetDict(workSrc, dictLen, 0, 0)
			enc.parseBalancedDict(workSrc, dictLen, d)

			for _, v := range e.tok[:e.nTok] {
				hist[simdTok][v]++
			}
			for _, v := range e.ll[:e.nLL] {
				hist[simdLL][v]++
			}
			for _, v := range e.offc[:e.nOffc] {
				hist[simdOffc][v]++
			}
			for _, v := range e.esc[:e.nEsc] {
				hist[simdEsc][v]++
			}
			for _, v := range e.lits[:e.nLits] {
				hist[simdLits][v]++
			}
			for _, v := range e.tail {
				hist[simdLits][v]++
			}
		}
	}

	tables := new(simdDictTables)
	anyPresent := false
	for k := range dictNumStreams {
		lo, hi := dictStreamRange(k)
		var total uint64
		for s := lo; s <= hi; s++ {
			total += hist[k][s]
		}
		if total == 0 {
			continue
		}

		// For structural LZ77 streams (tok/ll/offc/esc), add a +1 smoothing
		// floor over the valid symbol range with scaled observed counts so
		// larger blocks (new offsets/lengths) keep using Mode 1 without
		// invalidating the pre-trained table. For literals, use the observed
		// symbol set directly so the Pivco tree stays compact (minimal K_right
		// overhead on 256B-1KB blocks); blocks with unseen literal bytes fall
		// back cleanly to a new table or stored.
		var freqs []uint64
		syms := 2 * simdCodeBytes[k]
		if k == simdLits {
			freqs = hist[k][:syms]
		} else {
			scale := uint64(64)
			if total < 1024 {
				scale = max(scale, 65536/total)
			}
			var smoothed [256]uint64
			for s := lo; s <= hi; s++ {
				if f := hist[k][s]; f > 0 {
					smoothed[s] = f * scale
				} else {
					smoothed[s] = 1
				}
			}
			freqs = smoothed[:syms]
		}

		var lens [256]uint8
		if !pivco.BuildLengths(freqs, &lens) {
			continue
		}
		if (k == simdLL || k == simdOffc) && lens[0] != 0 {
			continue
		}
		if tables.tab[k].t.SetLengths(&lens) != nil {
			continue
		}
		tables.tab[k].lens = lens
		tables.tab[k].mode = simdCodeLens
		tables.tab[k].setNibbles(lens[:syms])
		tables.have[k] = true
		anyPresent = true
	}

	if !anyPresent {
		return nil
	}
	return tables
}
