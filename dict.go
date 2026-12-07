// Copyright 2025 MinIO Inc.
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
	"bytes"
	"encoding/binary"
	"sort"
	"sync"

	"github.com/zeebo/xxh3"
)

const (
	// maxDictSrcOffset is the maximum offset where a dictionary entry can start.
	maxDictSrcOffset = 65535

	// minDictSize is the minimum valid prefix dictionary size in bytes.
	minDictSize = 16

	// maxDictSize is the maximum valid prefix dictionary size in bytes (1 MiB).
	maxDictSize = 1 << 20

	// defaultDictSize is the default target size for BuildDict (64 KiB).
	defaultDictSize = 65536

	// dictPadding is the number of trailing zero slack bytes allocated after
	// content in the backing array so 8-byte and SIMD loads stay in bounds.
	dictPadding = 64

	// Versioned dictionary wire format constants.
	dictMagic         = "MZDT"
	dictVersion       = 1
	dictHeaderSize    = 4 + 1 + 1 + 4 // magic + version + flags + id
	dictFlagHasTables = 1 << 0
	dictKnownFlags    = dictFlagHasTables
)

// simdDictTables is an opaque placeholder for pre-trained SIMD entropy tables.
// It is nil when a dictionary only carries prefix content.
type simdDictTables struct{}

// Dict holds an immutable prefix dictionary (and optional pre-trained SIMD
// entropy tables) that can be shared safely across concurrent encoders and
// decoders.
type Dict struct {
	content []byte
	id      uint32
	tables  *simdDictTables

	// Lazily initialized pre-seeded LZ77 hash tables for dictionary encoding.
	// Stored positions are 1-based (index + 1 into content) so 0 denotes empty.
	superFastOnce sync.Once
	superFastTab  *[1 << 13]uint32

	fastestOnce sync.Once
	fastestTab  *[1 << 15]uint32

	balancedOnce     sync.Once
	balancedLongTab  *[1 << 17]uint32
	balancedShortTab *[1 << 14]uint32

	smallestOnce     sync.Once
	smallestLongTab  *[1 << bestLTableBits]uint64
	smallestShortTab *[1 << bestSTableBits]uint64
}

// BuildDictOptions configures BuildDict.
type BuildDictOptions struct {
	// TargetSize is the desired dictionary content size in bytes.
	// Defaults to 65536 (64 KiB) when <= 0, and is clamped to [16, 1<<20].
	TargetSize int

	// ID is an optional explicit dictionary identifier.
	// When 0, the ID is derived deterministically as uint32(xxh3.Hash(content)).
	ID uint32

	// TrainTables requests pre-trained SIMD entropy tables (reserved for future use).
	TrainTables bool
}

// newDictWithContent allocates an immutable Dict owning a copy of content with
// dictPadding trailing zero slack bytes in the backing slice.
func newDictWithContent(content []byte, id uint32, tables *simdDictTables) *Dict {
	buf := make([]byte, len(content)+dictPadding)
	copy(buf, content)
	return &Dict{
		content: buf[:len(content)],
		id:      id,
		tables:  tables,
	}
}

// NewRawDict constructs a Dict from raw prefix bytes.
// The content length must be in [16, 1<<20] bytes.
// The returned Dict owns an immutable copy of content and derives its ID
// deterministically via XXH3.
func NewRawDict(content []byte) (*Dict, error) {
	if len(content) < minDictSize || len(content) > maxDictSize {
		return nil, ErrCorrupt
	}
	id := uint32(xxh3.Hash(content))
	return newDictWithContent(content, id, nil), nil
}

// NewDict parses a versioned serialized dictionary produced by (*Dict).Bytes.
//
// Wire format:
//   - Magic: 4 bytes ("MZDT")
//   - Version: 1 byte (1)
//   - Flags: 1 byte (bit 0 = has pre-trained tables; unknown bits rejected)
//   - ID: 4 bytes little-endian uint32
//   - Content length: uvarint in [16, 1<<20]
//   - Content: exact contentLen bytes
//   - Optional tables payload when flag bit 0 is set
func NewDict(b []byte) (*Dict, error) {
	if len(b) < dictHeaderSize {
		return nil, ErrCorrupt
	}
	if string(b[:4]) != dictMagic {
		return nil, ErrCorrupt
	}
	if b[4] != dictVersion {
		return nil, ErrCorrupt
	}
	flags := b[5]
	if flags&^dictKnownFlags != 0 {
		return nil, ErrCorrupt
	}
	id := binary.LittleEndian.Uint32(b[6:10])

	contentLen, n := binary.Uvarint(b[dictHeaderSize:])
	if n <= 0 {
		return nil, ErrCorrupt
	}
	if contentLen < minDictSize || contentLen > maxDictSize {
		return nil, ErrCorrupt
	}

	rem := b[dictHeaderSize+n:]
	if uint64(len(rem)) < contentLen {
		return nil, ErrCorrupt
	}
	content := rem[:contentLen]
	rem = rem[contentLen:]

	var tables *simdDictTables
	if flags&dictFlagHasTables != 0 {
		var consumed int
		var err error
		tables, consumed, err = parseDictTables(rem)
		if err != nil {
			return nil, err
		}
		if consumed != len(rem) {
			return nil, ErrCorrupt
		}
	} else if len(rem) != 0 {
		return nil, ErrCorrupt
	}

	return newDictWithContent(content, id, tables), nil
}

// parseDictTables parses the optional pre-trained SIMD tables payload.
// Reserved for #4; returns ErrCorrupt until table serialization is implemented.
func parseDictTables(b []byte) (*simdDictTables, int, error) {
	_ = b
	return nil, 0, ErrCorrupt
}

// appendDictTables serializes optional pre-trained SIMD tables onto dst.
// Reserved for #4; no-op when tables is nil.
func appendDictTables(dst []byte, tables *simdDictTables) []byte {
	_ = tables
	return dst
}

// Bytes serializes the dictionary into the versioned MZDT binary format
// accepted by NewDict. Returns nil if d is nil.
func (d *Dict) Bytes() []byte {
	if d == nil {
		return nil
	}
	var flags byte
	if d.tables != nil {
		flags |= dictFlagHasTables
	}

	var lenBuf [binary.MaxVarintLen64]byte
	lenN := binary.PutUvarint(lenBuf[:], uint64(len(d.content)))

	out := make([]byte, 0, dictHeaderSize+lenN+len(d.content))
	out = append(out, dictMagic...)
	out = append(out, dictVersion, flags)
	out = binary.LittleEndian.AppendUint32(out, d.id)
	out = append(out, lenBuf[:lenN]...)
	out = append(out, d.content...)
	if d.tables != nil {
		out = appendDictTables(out, d.tables)
	}
	return out
}

// Content returns an immutable copy of the dictionary's prefix bytes.
// Returns nil if d is nil.
func (d *Dict) Content() []byte {
	if d == nil {
		return nil
	}
	out := make([]byte, len(d.content))
	copy(out, d.content)
	return out
}

// ID returns the dictionary identifier, or 0 if d is nil.
func (d *Dict) ID() uint32 {
	if d == nil {
		return 0
	}
	return d.id
}

// HasTables reports whether the dictionary carries pre-trained SIMD entropy tables.
func (d *Dict) HasTables() bool {
	return d != nil && d.tables != nil
}

// initSuperFastTable lazily builds and caches the 13-bit hash8 table for LevelSuperFast.
// Entries store 1-based positions into d.content (0 indicates an empty slot).
func (d *Dict) initSuperFastTable() *[1 << 13]uint32 {
	d.superFastOnce.Do(func() {
		const tableBits = 13
		tab := new([1 << tableBits]uint32)
		for i := 0; i <= len(d.content)-8; i++ {
			cv := load64(d.content, i)
			tab[hash8(cv, tableBits)] = uint32(i + 1)
		}
		d.superFastTab = tab
	})
	return d.superFastTab
}

// initFastestTable lazily builds and caches the 15-bit hash6 table for LevelFastest.
// Entries store 1-based positions into d.content (0 indicates an empty slot).
func (d *Dict) initFastestTable() *[1 << 15]uint32 {
	d.fastestOnce.Do(func() {
		const tableBits = 15
		tab := new([1 << tableBits]uint32)
		for i := 0; i <= len(d.content)-8; i++ {
			cv := load64(d.content, i)
			tab[hash6(cv, tableBits)] = uint32(i + 1)
		}
		d.fastestTab = tab
	})
	return d.fastestTab
}

// initBalancedTables lazily builds and caches the long (17-bit hash7) and short
// (14-bit hash4) tables for LevelBalanced.
// Entries store 1-based positions into d.content (0 indicates an empty slot).
func (d *Dict) initBalancedTables() (*[1 << 17]uint32, *[1 << 14]uint32) {
	d.balancedOnce.Do(func() {
		const (
			lTableBits = 17
			sTableBits = 14
		)
		lTab := new([1 << lTableBits]uint32)
		sTab := new([1 << sTableBits]uint32)
		for i := 0; i <= len(d.content)-8; i++ {
			cv := load64(d.content, i)
			lTab[hash7(cv, lTableBits)] = uint32(i + 1)
			sTab[hash4(cv, sTableBits)] = uint32(i + 1)
		}
		d.balancedLongTab = lTab
		d.balancedShortTab = sTab
	})
	return d.balancedLongTab, d.balancedShortTab
}

// initSmallestTables lazily builds and caches the 2-way long (hash8) and short
// (hash4) tables for LevelSmallest / LevelUltra.
// Entries pack two 1-based 32-bit positions into each uint64 (newest in low 32 bits).
func (d *Dict) initSmallestTables() (*[1 << bestLTableBits]uint64, *[1 << bestSTableBits]uint64) {
	d.smallestOnce.Do(func() {
		lTab := new([1 << bestLTableBits]uint64)
		sTab := new([1 << bestSTableBits]uint64)
		for i := 0; i <= len(d.content)-8; i++ {
			cv := load64(d.content, i)
			hl := hash8(cv, bestLTableBits)
			hs := hash4(cv, bestSTableBits)
			pos := uint64(i + 1)
			lTab[hl] = (lTab[hl] << 32) | pos
			sTab[hs] = (sTab[hs] << 32) | pos
		}
		d.smallestLongTab = lTab
		d.smallestShortTab = sTab
	})
	return d.smallestLongTab, d.smallestShortTab
}

// dictCandidate represents a scored recurring substring candidate for BuildDict.
type dictCandidate struct {
	text  string
	freq  uint32
	score uint64
}

// BuildDict constructs a deterministic prefix dictionary from representative
// samples. Recurring substrings are extracted, deduplicated, and ordered so the
// highest-frequency substrings sit at the END of the dictionary (closest to the
// start of encoded blocks for minimal LZ77 match offsets).
func BuildDict(samples [][]byte, opts *BuildDictOptions) (*Dict, error) {
	targetSize := defaultDictSize
	var explicitID uint32
	if opts != nil {
		if opts.TargetSize > 0 {
			targetSize = opts.TargetSize
		}
		explicitID = opts.ID
	}
	if targetSize < minDictSize {
		targetSize = minDictSize
	}
	if targetSize > maxDictSize {
		targetSize = maxDictSize
	}

	var totalBytes int
	for _, s := range samples {
		totalBytes += len(s)
	}
	if totalBytes < minDictSize {
		return nil, ErrCorrupt
	}

	const (
		kmerLen      = 8
		maxSegLen    = 64
		maxScanBytes = 2 << 20 // cap per-pass scan work to keep BuildDict fast
	)

	scanSamples := samples
	scanBytes := totalBytes
	if totalBytes > maxScanBytes {
		scanSamples, scanBytes = sampleDictWindows(samples, totalBytes, maxScanBytes)
	}

	// Pass 1: count 8-byte k-mer frequencies across scanned samples.
	kmerFreq := make(map[uint64]uint32, min(scanBytes, 1<<18))
	for _, s := range scanSamples {
		if len(s) < kmerLen {
			continue
		}
		for i := 0; i <= len(s)-kmerLen; i++ {
			k := binary.LittleEndian.Uint64(s[i:])
			kmerFreq[k]++
		}
	}

	// Pass 2: extract recurring segments (kmerFreq >= 2) bounded to [8, 64] bytes.
	// Split segments when k-mer frequency shifts by >2x so hot patterns separate
	// cleanly from adjacent colder patterns.
	candMap := make(map[string]dictCandidate, 1024)
	recordCandidate := func(seg []byte, freqSum uint64, freqCnt uint32) {
		if len(seg) < kmerLen || freqCnt == 0 {
			return
		}
		avgFreq := uint32(freqSum / uint64(freqCnt))
		if avgFreq < 2 {
			return
		}
		score := uint64(avgFreq) * uint64(len(seg))
		key := string(seg)
		if prev, ok := candMap[key]; !ok || score > prev.score || (score == prev.score && avgFreq > prev.freq) {
			candMap[key] = dictCandidate{
				text:  key,
				freq:  avgFreq,
				score: score,
			}
		}
	}

	for _, s := range scanSamples {
		if len(s) < kmerLen {
			continue
		}
		n := len(s) - kmerLen + 1
		i := 0
		for i < n {
			f := kmerFreq[binary.LittleEndian.Uint64(s[i:])]
			if f < 2 {
				i++
				continue
			}
			segStart := i
			freqSum := uint64(f)
			freqCnt := uint32(1)
			minF := f
			maxF := f
			i++
			for i < n && (i-segStart)+kmerLen <= maxSegLen {
				nf := kmerFreq[binary.LittleEndian.Uint64(s[i:])]
				if nf < 2 {
					break
				}
				if nf*2 < minF || nf > maxF*2 {
					break
				}
				if nf < minF {
					minF = nf
				}
				if nf > maxF {
					maxF = nf
				}
				freqSum += uint64(nf)
				freqCnt++
				i++
			}
			segEnd := min(i-1+kmerLen, len(s))
			recordCandidate(s[segStart:segEnd], freqSum, freqCnt)
		}
	}

	candidates := make([]dictCandidate, 0, len(candMap))
	for _, c := range candMap {
		candidates = append(candidates, c)
	}
	// Deterministic total order: highest score first, then frequency, then length, then lexicographical.
	sort.Slice(candidates, func(i, j int) bool {
		if candidates[i].score != candidates[j].score {
			return candidates[i].score > candidates[j].score
		}
		if candidates[i].freq != candidates[j].freq {
			return candidates[i].freq > candidates[j].freq
		}
		if len(candidates[i].text) != len(candidates[j].text) {
			return len(candidates[i].text) > len(candidates[j].text)
		}
		return candidates[i].text < candidates[j].text
	})

	// Pass 3: greedily select non-overlapping/deduplicated high-value substrings
	// up to targetSize.
	seenKmers := make(map[uint64]struct{}, targetSize)
	selected := make([]string, 0, 256)
	usedBytes := 0

	isNovel := func(b []byte) bool {
		if len(b) < kmerLen {
			return false
		}
		total := len(b) - kmerLen + 1
		novel := 0
		for i := 0; i < total; i++ {
			k := binary.LittleEndian.Uint64(b[i:])
			if _, ok := seenKmers[k]; !ok {
				novel++
			}
		}
		return novel*2 >= total
	}
	markSeen := func(b []byte) {
		for i := 0; i <= len(b)-kmerLen; i++ {
			k := binary.LittleEndian.Uint64(b[i:])
			seenKmers[k] = struct{}{}
		}
	}

	for _, c := range candidates {
		if usedBytes >= targetSize {
			break
		}
		if len(c.text) > targetSize-usedBytes {
			continue
		}
		cb := []byte(c.text)
		if !isNovel(cb) {
			continue
		}
		selected = append(selected, c.text)
		usedBytes += len(c.text)
		markSeen(cb)
	}

	// Pass 4: if space remains (e.g. small or low-repetition corpora), append
	// deduplicated raw sample chunks at lower priority (placed before hot substrings).
	if usedBytes < targetSize {
		seenChunks := make(map[string]struct{}, len(selected))
		for _, s := range selected {
			seenChunks[s] = struct{}{}
		}
		for _, s := range samples {
			if usedBytes >= targetSize {
				break
			}
			for off := 0; off < len(s) && usedBytes < targetSize; off += maxSegLen {
				end := min(off+maxSegLen, len(s))
				chunk := s[off:end]
				if len(chunk) > targetSize-usedBytes {
					chunk = chunk[:targetSize-usedBytes]
				}
				if len(chunk) == 0 {
					continue
				}
				if len(chunk) >= kmerLen && !isNovel(chunk) {
					continue
				}
				key := string(chunk)
				if _, dup := seenChunks[key]; dup {
					continue
				}
				seenChunks[key] = struct{}{}
				selected = append(selected, key)
				usedBytes += len(chunk)
				if len(chunk) >= kmerLen {
					markSeen(chunk)
				}
			}
		}
	}

	// Assemble content with lowest-priority chunks first and highest-frequency
	// substrings at the END (closest to the start of encoded blocks).
	var content bytes.Buffer
	content.Grow(max(usedBytes, minDictSize))
	for i := len(selected) - 1; i >= 0; i-- {
		content.WriteString(selected[i])
	}

	// If deduplication reduced total content below minDictSize (e.g. many copies
	// of a tiny <16B sample), fill the prefix with raw sample bytes up to minDictSize.
	if content.Len() < minDictSize {
		need := minDictSize - content.Len()
		prefix := make([]byte, 0, minDictSize)
		for _, s := range samples {
			if len(prefix) >= need {
				break
			}
			take := min(len(s), need-len(prefix))
			prefix = append(prefix, s[:take]...)
		}
		prefix = append(prefix, content.Bytes()...)
		content.Reset()
		content.Write(prefix)
	}

	finalContent := content.Bytes()
	id := explicitID
	if id == 0 {
		id = uint32(xxh3.Hash(finalContent))
	}
	return newDictWithContent(finalContent, id, nil), nil
}

// sampleDictWindows deterministically selects evenly spaced contiguous windows
// from samples summing to at most budget bytes.
func sampleDictWindows(samples [][]byte, totalBytes, budget int) ([][]byte, int) {
	const winSize = 4096
	if totalBytes <= budget || budget <= 0 {
		return samples, totalBytes
	}
	numWins := max(budget/winSize, 1)
	step := totalBytes / numWins
	if step < winSize {
		step = winSize
	}

	out := make([][]byte, 0, numWins+1)
	scanned := 0
	nextPick := 0
	pos := 0
	for _, s := range samples {
		if len(s) == 0 {
			continue
		}
		sEnd := pos + len(s)
		for nextPick < sEnd && scanned < budget {
			off := nextPick - pos
			if off < 0 {
				off = 0
			}
			take := min(winSize, len(s)-off, budget-scanned)
			if take <= 0 {
				break
			}
			out = append(out, s[off:off+take])
			scanned += take
			nextPick += step
		}
		pos = sEnd
		if scanned >= budget {
			break
		}
	}
	return out, scanned
}
