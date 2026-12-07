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
	"errors"
	"fmt"
	"sync"
	"testing"

	"github.com/zeebo/xxh3"
)

func makePatternBytes(n int) []byte {
	b := make([]byte, n)
	for i := range b {
		b[i] = byte((i*31 + 17) & 0xff)
	}
	return b
}

func TestNewDictRoundTrip(t *testing.T) {
	sizes := []int{minDictSize, 64, 4096, defaultDictSize, maxDictSize}
	for _, sz := range sizes {
		t.Run(fmt.Sprintf("size=%d", sz), func(t *testing.T) {
			raw := makePatternBytes(sz)
			d, err := NewRawDict(raw)
			if err != nil {
				t.Fatalf("NewRawDict(%d) failed: %v", sz, err)
			}

			wantID := uint32(xxh3.Hash(raw))
			if d.ID() != wantID {
				t.Fatalf("ID() = 0x%08x, want 0x%08x", d.ID(), wantID)
			}
			if d.HasTables() {
				t.Fatalf("HasTables() = true, want false")
			}
			if !bytes.Equal(d.Content(), raw) {
				t.Fatalf("Content() mismatch")
			}

			// Verify +64 zero slack bytes in backing slice without modifying len(content).
			if len(d.content) != sz {
				t.Fatalf("len(d.content) = %d, want %d", len(d.content), sz)
			}
			if cap(d.content) < sz+dictPadding {
				t.Fatalf("cap(d.content) = %d, want >= %d", cap(d.content), sz+dictPadding)
			}
			slack := d.content[:sz+dictPadding][sz:]
			for i, v := range slack {
				if v != 0 {
					t.Fatalf("slack[%d] = %d, want 0", i, v)
				}
			}

			// Verify wire header and round-trip.
			wire := d.Bytes()
			if string(wire[:4]) != dictMagic {
				t.Fatalf("magic = %q, want %q", wire[:4], dictMagic)
			}
			if wire[4] != dictVersion {
				t.Fatalf("version = %d, want %d", wire[4], dictVersion)
			}
			if wire[5] != 0 {
				t.Fatalf("flags = 0x%02x, want 0", wire[5])
			}
			if gotID := binary.LittleEndian.Uint32(wire[6:10]); gotID != wantID {
				t.Fatalf("wire ID = 0x%08x, want 0x%08x", gotID, wantID)
			}

			d2, err := NewDict(wire)
			if err != nil {
				t.Fatalf("NewDict round-trip failed: %v", err)
			}
			if d2.ID() != d.ID() {
				t.Fatalf("round-trip ID = 0x%08x, want 0x%08x", d2.ID(), d.ID())
			}
			if d2.HasTables() != d.HasTables() {
				t.Fatalf("round-trip HasTables = %v, want %v", d2.HasTables(), d.HasTables())
			}
			if !bytes.Equal(d2.Content(), raw) {
				t.Fatalf("round-trip Content mismatch")
			}
			if !bytes.Equal(d2.Bytes(), wire) {
				t.Fatalf("round-trip Bytes mismatch")
			}

			// Verify defensive copy on Content().
			c := d2.Content()
			c[0] ^= 0xff
			if d2.Content()[0] != raw[0] {
				t.Fatalf("mutating Content() mutated Dict")
			}
		})
	}

	// Nil receiver safety.
	var nilDict *Dict
	if nilDict.Bytes() != nil || nilDict.Content() != nil || nilDict.ID() != 0 || nilDict.HasTables() {
		t.Fatalf("nil *Dict methods returned unexpected non-zero values")
	}
}

func TestNewRawDict(t *testing.T) {
	for _, badLen := range []int{0, 1, minDictSize - 1, maxDictSize + 1} {
		if _, err := NewRawDict(make([]byte, badLen)); !errors.Is(err, ErrCorrupt) {
			t.Fatalf("NewRawDict(len=%d) err = %v, want ErrCorrupt", badLen, err)
		}
	}

	src := makePatternBytes(128)
	orig := append([]byte(nil), src...)
	d, err := NewRawDict(src)
	if err != nil {
		t.Fatalf("NewRawDict failed: %v", err)
	}
	// Mutating caller's slice must not affect Dict.
	for i := range src {
		src[i] ^= 0xaa
	}
	if !bytes.Equal(d.Content(), orig) {
		t.Fatalf("Dict content changed after mutating caller slice")
	}
}

func TestNewDictRejectsMalformed(t *testing.T) {
	validDict, err := NewRawDict(makePatternBytes(64))
	if err != nil {
		t.Fatalf("NewRawDict failed: %v", err)
	}
	validWire := validDict.Bytes()

	buildWire := func(magic string, ver, flags byte, id uint32, contentLen uint64, body []byte) []byte {
		var b []byte
		b = append(b, magic...)
		b = append(b, ver, flags)
		b = binary.LittleEndian.AppendUint32(b, id)
		b = binary.AppendUvarint(b, contentLen)
		b = append(b, body...)
		return b
	}

	cases := []struct {
		name string
		data []byte
	}{
		{"empty", nil},
		{"short_header", validWire[:dictHeaderSize-1]},
		{"bad_magic", append([]byte("XXXX"), validWire[4:]...)},
		{"bad_version_0", buildWire(dictMagic, 0, 0, 1, 16, make([]byte, 16))},
		{"bad_version_2", buildWire(dictMagic, 2, 0, 1, 16, make([]byte, 16))},
		{"unknown_flag_bit1", buildWire(dictMagic, dictVersion, 1<<1, 1, 16, make([]byte, 16))},
		{"unknown_flag_all", buildWire(dictMagic, dictVersion, 0xff, 1, 16, make([]byte, 16))},
		{"tables_flag_unimplemented_empty", buildWire(dictMagic, dictVersion, dictFlagHasTables, 1, 16, make([]byte, 16))},
		{"tables_flag_unimplemented_payload", buildWire(dictMagic, dictVersion, dictFlagHasTables, 1, 16, make([]byte, 24))},
		{"missing_varint", validWire[:dictHeaderSize]},
		{"varint_overflow", append(append([]byte(nil), validWire[:dictHeaderSize]...), bytes.Repeat([]byte{0x80}, 11)...)},
		{"too_short_0", buildWire(dictMagic, dictVersion, 0, 1, 0, nil)},
		{"too_short_15", buildWire(dictMagic, dictVersion, 0, 1, minDictSize-1, make([]byte, minDictSize-1))},
		{"too_long", buildWire(dictMagic, dictVersion, 0, 1, maxDictSize+1, make([]byte, 32))},
		{"truncated_content", validWire[:len(validWire)-1]},
		{"trailing_garbage", append(append([]byte(nil), validWire...), 0x42)},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			d, err := NewDict(tc.data)
			if err == nil || d != nil {
				t.Fatalf("NewDict(%s) = (%v, %v), want (nil, error)", tc.name, d, err)
			}
			if !errors.Is(err, ErrCorrupt) {
				t.Fatalf("NewDict(%s) err = %v, want ErrCorrupt", tc.name, err)
			}
		})
	}
}

func TestBuildDictDeterministicAndOrdered(t *testing.T) {
	hot := []byte(`"status":"ok","service":"treedb-gateway"`)
	warm := []byte(`"region":"us-west-2","tier":"primary"`)
	cold := []byte(`"debug_trace_flag":"verbose_mode_1"`)

	var samples [][]byte
	for i := 0; i < 200; i++ {
		var buf bytes.Buffer
		fmt.Fprintf(&buf, `{"id":%06d,`, i)
		buf.Write(hot)
		if i%5 == 0 {
			buf.WriteByte(',')
			buf.Write(warm)
		}
		if i%40 == 0 {
			buf.WriteByte(',')
			buf.Write(cold)
		}
		fmt.Fprintf(&buf, `,"nonce":"%08x"}`, i*2654435761)
		samples = append(samples, buf.Bytes())
	}

	opts := &BuildDictOptions{TargetSize: 2048}
	d1, err := BuildDict(samples, opts)
	if err != nil {
		t.Fatalf("BuildDict #1 failed: %v", err)
	}
	d2, err := BuildDict(samples, opts)
	if err != nil {
		t.Fatalf("BuildDict #2 failed: %v", err)
	}

	if !bytes.Equal(d1.Bytes(), d2.Bytes()) {
		t.Fatalf("BuildDict is not deterministic")
	}
	if d1.ID() != uint32(xxh3.Hash(d1.Content())) {
		t.Fatalf("BuildDict default ID mismatch")
	}
	if d1.HasTables() {
		t.Fatalf("BuildDict HasTables = true, want false in #2")
	}
	if len(d1.Content()) < minDictSize || len(d1.Content()) > 2048 {
		t.Fatalf("len(content) = %d, want in [%d, 2048]", len(d1.Content()), minDictSize)
	}

	content := d1.Content()
	hotIdx := bytes.LastIndex(content, hot)
	warmIdx := bytes.LastIndex(content, warm)
	coldIdx := bytes.LastIndex(content, cold)
	if hotIdx < 0 || warmIdx < 0 || coldIdx < 0 {
		t.Fatalf("missing expected patterns in built dict: hot=%d warm=%d cold=%d", hotIdx, warmIdx, coldIdx)
	}
	if !(hotIdx > warmIdx && warmIdx > coldIdx) {
		t.Fatalf("expected LZ77 frequency ordering (most frequent at END): hotIdx=%d, warmIdx=%d, coldIdx=%d (len=%d)",
			hotIdx, warmIdx, coldIdx, len(content))
	}

	// Explicit ID override.
	dExplicit, err := BuildDict(samples, &BuildDictOptions{TargetSize: 2048, ID: 0xdeadbeef})
	if err != nil {
		t.Fatalf("BuildDict explicit ID failed: %v", err)
	}
	if dExplicit.ID() != 0xdeadbeef {
		t.Fatalf("explicit ID = 0x%08x, want 0xdeadbeef", dExplicit.ID())
	}
	if !bytes.Equal(dExplicit.Content(), d1.Content()) {
		t.Fatalf("explicit ID changed content")
	}

	// Round-trip built dict through NewDict.
	parsed, err := NewDict(dExplicit.Bytes())
	if err != nil {
		t.Fatalf("NewDict(built.Bytes()) failed: %v", err)
	}
	if parsed.ID() != 0xdeadbeef || !bytes.Equal(parsed.Content(), d1.Content()) {
		t.Fatalf("round-trip of built dict mismatched")
	}

	// Empty / too-small samples rejected.
	if _, err := BuildDict(nil, nil); !errors.Is(err, ErrCorrupt) {
		t.Fatalf("BuildDict(nil) err = %v, want ErrCorrupt", err)
	}
	if _, err := BuildDict([][]byte{[]byte("tiny")}, nil); !errors.Is(err, ErrCorrupt) {
		t.Fatalf("BuildDict(tiny) err = %v, want ErrCorrupt", err)
	}

	// Small corpus (total unique bytes <= TargetSize) and tiny repeated samples.
	smallSamples := [][]byte{[]byte("01234567"), []byte("01234567"), []byte("01234567")}
	dSmall, err := BuildDict(smallSamples, &BuildDictOptions{TargetSize: 1024})
	if err != nil {
		t.Fatalf("BuildDict(smallSamples) failed: %v", err)
	}
	if len(dSmall.Content()) < minDictSize {
		t.Fatalf("len(dSmall.Content()) = %d, want >= %d", len(dSmall.Content()), minDictSize)
	}

	// TargetSize clamping (< minDictSize -> minDictSize, > maxDictSize -> maxDictSize).
	dClampedMin, err := BuildDict(samples, &BuildDictOptions{TargetSize: 4})
	if err != nil {
		t.Fatalf("BuildDict(TargetSize=4) failed: %v", err)
	}
	if len(dClampedMin.Content()) != minDictSize {
		t.Fatalf("clamped min len = %d, want %d", len(dClampedMin.Content()), minDictSize)
	}

	// Large corpus (> maxScanBytes = 2 MiB) exercises deterministic window sampling.
	bigSamples := make([][]byte, 1000)
	for i := range bigSamples {
		var buf bytes.Buffer
		for j := 0; j < 40; j++ {
			fmt.Fprintf(&buf, `{"rec":%07d,`, i*40+j)
			buf.Write(hot)
			buf.WriteString("}\n")
		}
		bigSamples[i] = buf.Bytes()
	}
	dBig1, err := BuildDict(bigSamples, &BuildDictOptions{TargetSize: 4096})
	if err != nil {
		t.Fatalf("BuildDict(bigSamples) #1 failed: %v", err)
	}
	dBig2, err := BuildDict(bigSamples, &BuildDictOptions{TargetSize: 4096})
	if err != nil {
		t.Fatalf("BuildDict(bigSamples) #2 failed: %v", err)
	}
	if !bytes.Equal(dBig1.Bytes(), dBig2.Bytes()) {
		t.Fatalf("BuildDict(bigSamples) is not deterministic")
	}
	if bytes.Index(dBig1.Content(), hot) < 0 {
		t.Fatalf("BuildDict(bigSamples) missing hot pattern")
	}
}

func TestDictConcurrentRead(t *testing.T) {
	raw := makePatternBytes(8192)
	d, err := NewRawDict(raw)
	if err != nil {
		t.Fatalf("NewRawDict failed: %v", err)
	}
	wantID := d.ID()
	wantWire := d.Bytes()

	const workers = 16
	const iters = 32
	var wg sync.WaitGroup
	wg.Add(workers)
	for g := 0; g < workers; g++ {
		go func() {
			defer wg.Done()
			for i := 0; i < iters; i++ {
				if d.ID() != wantID {
					t.Errorf("concurrent ID mismatch")
					return
				}
				if d.HasTables() {
					t.Errorf("concurrent HasTables = true")
					return
				}
				if !bytes.Equal(d.Content(), raw) {
					t.Errorf("concurrent Content mismatch")
					return
				}
				if !bytes.Equal(d.Bytes(), wantWire) {
					t.Errorf("concurrent Bytes mismatch")
					return
				}
				sf := d.initSuperFastTable()
				ft := d.initFastestTable()
				bl, bs := d.initBalancedTables()
				sl, ss := d.initSmallestTables()
				if sf == nil || ft == nil || bl == nil || bs == nil || sl == nil || ss == nil {
					t.Errorf("nil lazy hash table")
					return
				}
			}
		}()
	}
	wg.Wait()
}

func FuzzNewDict(f *testing.F) {
	if d, err := NewRawDict(makePatternBytes(minDictSize)); err == nil {
		f.Add(d.Bytes())
	}
	if d, err := NewRawDict(makePatternBytes(256)); err == nil {
		f.Add(d.Bytes())
	}
	f.Add([]byte("MZDT\x01\x00\x01\x02\x03\x04\x100123456789abcdef"))
	f.Add([]byte("MZDT\x01\x01\x01\x02\x03\x04\x100123456789abcdef"))
	f.Add([]byte("MZDT\x02\x00\x00\x00\x00\x00\x100123456789abcdef"))
	f.Add([]byte("BAD!"))
	f.Add([]byte{})

	f.Fuzz(func(t *testing.T, data []byte) {
		d, err := NewDict(data)
		if err != nil {
			if d != nil {
				t.Fatalf("NewDict returned non-nil *Dict with err=%v", err)
			}
			return
		}
		if d == nil {
			t.Fatalf("NewDict returned nil *Dict with nil err")
		}
		c := d.Content()
		if len(c) < minDictSize || len(c) > maxDictSize {
			t.Fatalf("invalid content length %d", len(c))
		}
		if d.HasTables() {
			t.Fatalf("unexpected HasTables=true")
		}
		wire := d.Bytes()
		d2, err := NewDict(wire)
		if err != nil {
			t.Fatalf("round-trip NewDict(d.Bytes()) failed: %v", err)
		}
		if d2.ID() != d.ID() || !bytes.Equal(d2.Content(), c) {
			t.Fatalf("round-trip mismatch")
		}
	})
}
