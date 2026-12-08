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
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"math/rand"
	"sync"
	"testing"
)

// makeDictJSONRecord generates a realistic structured JSON record of at least
// targetSize bytes using deterministic pseudo-random field values.
func makeDictJSONRecord(seed int64, targetSize int) []byte {
	rng := rand.New(rand.NewSource(seed))
	if targetSize == 0 {
		return nil
	}
	var buf bytes.Buffer
	buf.Grow(targetSize + 256)
	statuses := []string{"active", "pending", "completed", "archived"}
	regions := []string{"us-east-1", "us-west-2", "eu-central-1", "ap-northeast-1"}
	tiers := []string{"enterprise", "pro", "starter"}
	for idx := 0; buf.Len() < targetSize; idx++ {
		if idx > 0 {
			buf.WriteByte('\n')
		}
		fmt.Fprintf(&buf,
			`{"event_id":"evt_%08x","tenant_id":"org_production_%03d","service":"treedb-ingest-gateway","region":"%s","status":"%s","tier":"%s","metrics":{"latency_ms":%d,"bytes_in":%d,"bytes_out":%d,"cache_hit":%t},"tags":["storage","compression","simd","dictionary"]}`,
			rng.Uint32(),
			rng.Intn(100),
			regions[rng.Intn(len(regions))],
			statuses[rng.Intn(len(statuses))],
			tiers[rng.Intn(len(tiers))],
			rng.Intn(500),
			rng.Intn(65536),
			rng.Intn(65536),
			rng.Intn(2) == 0,
		)
	}
	b := buf.Bytes()
	if len(b) > targetSize {
		b = b[:targetSize]
	}
	out := make([]byte, len(b))
	copy(out, b)
	return out
}

func makeDictJSONCorpus(t testing.TB, count, recSize, dictSize int) (*Dict, [][]byte) {
	t.Helper()
	samples := make([][]byte, count)
	for i := range samples {
		samples[i] = makeDictJSONRecord(int64(1000+i), recSize)
	}
	d, err := BuildDict(samples, &BuildDictOptions{TargetSize: dictSize})
	if err != nil {
		t.Fatalf("BuildDict failed: %v", err)
	}
	return d, samples
}

func makeRandomBytes(seed int64, n int) []byte {
	if n == 0 {
		return nil
	}
	rng := rand.New(rand.NewSource(seed))
	b := make([]byte, n)
	rng.Read(b)
	return b
}

func TestDictRoundTripAllLevelsAndSizes(t *testing.T) {
	d, _ := makeDictJSONCorpus(t, 64, 1024, 16384)
	levels := []struct {
		name  string
		level int
	}{
		{"SuperFastSIMD", LevelSuperFastSIMD},
		{"FastestSIMD", LevelFastestSIMD},
		{"BalancedSIMD", LevelBalancedSIMD},
		{"SmallestSIMD", LevelSmallestSIMD},
		{"SuperFastSIMD_Delta", LevelSuperFastSIMD | LevelSIMDDelta},
		{"FastestSIMD_Delta", LevelFastestSIMD | LevelSIMDDelta},
		{"BalancedSIMD_Delta", LevelBalancedSIMD | LevelSIMDDelta},
		{"Uncompressed", LevelUncompressed},
		{"MappedFastest", LevelFastest},
	}
	sizes := []int{0, 1, 15, 64, 256, 1024, 4096, 16384, 65536, 262144}

	for _, lv := range levels {
		t.Run(lv.name, func(t *testing.T) {
			enc := NewDictEncoder(lv.level)
			dec := NewDictDecoder()
			var encBuf, decBuf []byte

			for _, sz := range sizes {
				for _, kind := range []string{"json", "random"} {
					var src []byte
					if kind == "json" {
						src = makeDictJSONRecord(int64(50000+sz), sz)
					} else {
						src = makeRandomBytes(int64(90000+sz), sz)
					}

					// Reusable encoder/decoder path.
					var err error
					encBuf, err = enc.Encode(encBuf[:0], src, d)
					if err != nil {
						t.Fatalf("size=%d kind=%s enc.Encode: %v", sz, kind, err)
					}
					decBuf, err = dec.Decode(decBuf[:0], encBuf, d)
					if err != nil {
						t.Fatalf("size=%d kind=%s dec.Decode: %v", sz, kind, err)
					}
					if !bytes.Equal(decBuf, src) {
						t.Fatalf("size=%d kind=%s reusable mismatch: got %d bytes, want %d bytes", sz, kind, len(decBuf), len(src))
					}

					// One-shot EncodeDict/DecodeDict path.
					gotEnc, err := EncodeDict(nil, src, lv.level, d)
					if err != nil {
						t.Fatalf("size=%d kind=%s EncodeDict: %v", sz, kind, err)
					}
					gotDec, err := DecodeDict(nil, gotEnc, d)
					if err != nil {
						t.Fatalf("size=%d kind=%s DecodeDict: %v", sz, kind, err)
					}
					if !bytes.Equal(gotDec, src) {
						t.Fatalf("size=%d kind=%s one-shot mismatch", sz, kind)
					}
				}
			}
		})
	}
}

func TestDictZeroLiteralAndSmallDictEdgeCases(t *testing.T) {
	// Test small dictionary sizes including < simdMaxLen (32) and exact substrings
	// of the dictionary (which produce 0 literals!).
	dictSizes := []int{16, 24, 31, 32, 64, 4096}
	levels := []int{LevelSuperFastSIMD, LevelFastestSIMD, LevelBalancedSIMD, LevelSmallestSIMD}

	for _, ds := range dictSizes {
		raw := makeDictJSONRecord(int64(777+ds), ds)
		d, err := NewRawDict(raw)
		if err != nil {
			t.Fatalf("NewRawDict(%d): %v", ds, err)
		}
		// Build a 512-byte payload entirely composed of copies of d.content.
		var zeroLit []byte
		for len(zeroLit) < 512 {
			zeroLit = append(zeroLit, raw...)
		}
		zeroLit = zeroLit[:512]

		for _, lv := range levels {
			enc, err := EncodeDict(nil, zeroLit, lv, d)
			if err != nil {
				t.Fatalf("dictSize=%d level=%d EncodeDict: %v", ds, lv, err)
			}
			dec, err := DecodeDict(nil, enc, d)
			if err != nil {
				t.Fatalf("dictSize=%d level=%d DecodeDict: %v", ds, lv, err)
			}
			if !bytes.Equal(dec, zeroLit) {
				t.Fatalf("dictSize=%d level=%d round-trip mismatch on zero-literal payload", ds, lv)
			}
		}
	}
}

func TestDictCompressionRatioImprovement(t *testing.T) {
	d, _ := makeDictJSONCorpus(t, 64, 1024, 32768)
	levels := []struct {
		name  string
		level int
	}{
		{"SuperFastSIMD", LevelSuperFastSIMD},
		{"FastestSIMD", LevelFastestSIMD},
		{"BalancedSIMD", LevelBalancedSIMD},
		{"SmallestSIMD", LevelSmallestSIMD},
	}

	for _, sz := range []int{256, 512, 1024, 4096} {
		// Unseen test record (different seed from training corpus).
		src := makeDictJSONRecord(int64(999999+sz), sz)
		for _, lv := range levels {
			noDict, err := Encode(nil, src, lv.level)
			if err != nil {
				t.Fatalf("Encode(%s, %d): %v", lv.name, sz, err)
			}
			withDict, err := EncodeDict(nil, src, lv.level, d)
			if err != nil {
				t.Fatalf("EncodeDict(%s, %d): %v", lv.name, sz, err)
			}
			got, err := DecodeDict(nil, withDict, d)
			if err != nil {
				t.Fatalf("DecodeDict(%s, %d): %v", lv.name, sz, err)
			}
			if !bytes.Equal(got, src) {
				t.Fatalf("round-trip mismatch for %s size %d", lv.name, sz)
			}
			if len(withDict) >= len(noDict) {
				t.Errorf("%s size=%d: expected dict (%d B) < non-dict (%d B)", lv.name, sz, len(withDict), len(noDict))
			}
			t.Logf("%s size=%4d: no-dict=%4d B, dict=%4d B (%.2fx smaller)",
				lv.name, sz, len(noDict), len(withDict), float64(len(noDict))/float64(len(withDict)))
		}
	}
}

func TestDictSwitchingAndInvalidation(t *testing.T) {
	d1, _ := makeDictJSONCorpus(t, 32, 1024, 8192)
	// Build a completely different dictionary with distinct content.
	var samples2 [][]byte
	for i := range 32 {
		samples2 = append(samples2, []byte(fmt.Sprintf(
			"ALPHA_BETA_GAMMA_DELTA_EPSILON_%04d: key=value_namespace_secondary_payload_template_xyz_%06d\n",
			i, i*37,
		)))
	}
	d2, err := BuildDict(samples2, &BuildDictOptions{TargetSize: 8192})
	if err != nil {
		t.Fatalf("BuildDict d2: %v", err)
	}

	levels := []int{LevelSuperFastSIMD, LevelFastestSIMD, LevelBalancedSIMD, LevelSmallestSIMD}
	for _, lv := range levels {
		enc := NewDictEncoder(lv)
		dec := NewDictDecoder()
		var eBuf, dBuf []byte

		seq := []struct {
			d   *Dict
			src []byte
		}{
			{d1, makeDictJSONRecord(1, 512)},
			{d1, makeDictJSONRecord(2, 1024)},
			{d2, bytes.Repeat(samples2[0], 10)},
			{d2, bytes.Repeat(samples2[1], 100)}, // large enough to trigger dirtyFull on SuperFast/Fastest
			{d1, makeDictJSONRecord(3, 512)},
			{nil, makeDictJSONRecord(4, 1024)},
			{d1, makeDictJSONRecord(5, 256)},
			{d2, bytes.Repeat(samples2[2], 8)},
		}

		for step, tc := range seq {
			var err error
			eBuf, err = enc.Encode(eBuf[:0], tc.src, tc.d)
			if err != nil {
				t.Fatalf("level=%d step=%d Encode: %v", lv, step, err)
			}
			dBuf, err = dec.Decode(dBuf[:0], eBuf, tc.d)
			if err != nil {
				t.Fatalf("level=%d step=%d Decode: %v", lv, step, err)
			}
			if !bytes.Equal(dBuf, tc.src) {
				t.Fatalf("level=%d step=%d mismatch", lv, step)
			}
		}
	}
}

func TestDictZeroAllocsSteadyState(t *testing.T) {
	d, _ := makeDictJSONCorpus(t, 32, 1024, 16384)
	src := makeDictJSONRecord(4242, 1024)
	levels := []struct {
		name  string
		level int
	}{
		{"SuperFastSIMD", LevelSuperFastSIMD},
		{"FastestSIMD", LevelFastestSIMD},
		{"BalancedSIMD", LevelBalancedSIMD},
		{"SmallestSIMD", LevelSmallestSIMD},
	}

	for _, lv := range levels {
		t.Run(lv.name, func(t *testing.T) {
			enc := NewDictEncoder(lv.level)
			dec := NewDictDecoder()
			encBuf := make([]byte, MaxEncodedLen(len(src)))
			decBuf := make([]byte, len(src))

			// Warm up once.
			var err error
			encBuf, err = enc.Encode(encBuf[:0], src, d)
			if err != nil {
				t.Fatalf("warmup Encode: %v", err)
			}
			decBuf, err = dec.Decode(decBuf[:0], encBuf, d)
			if err != nil {
				t.Fatalf("warmup Decode: %v", err)
			}
			if !bytes.Equal(decBuf, src) {
				t.Fatalf("warmup mismatch")
			}

			encAllocs := testing.AllocsPerRun(50, func() {
				var e error
				encBuf, e = enc.Encode(encBuf[:0], src, d)
				if e != nil {
					t.Fatalf("Encode: %v", e)
				}
			})
			if encAllocs != 0 {
				t.Errorf("Encode allocs/op = %.1f, want 0", encAllocs)
			}

			decAllocs := testing.AllocsPerRun(50, func() {
				var e error
				decBuf, e = dec.Decode(decBuf[:0], encBuf, d)
				if e != nil {
					t.Fatalf("Decode: %v", e)
				}
			})
			if decAllocs != 0 {
				t.Errorf("Decode allocs/op = %.1f, want 0", decAllocs)
			}
		})
	}
}

func TestDictInvalidLevelsAndNilDict(t *testing.T) {
	d, _ := makeDictJSONCorpus(t, 16, 512, 4096)
	src := makeDictJSONRecord(123, 512)

	for _, bad := range []int{-99, 99, 1000, LevelSIMDDelta | LevelSmallestSIMD} {
		if _, err := EncodeDict(nil, src, bad, d); !errors.Is(err, ErrInvalidLevel) {
			t.Errorf("EncodeDict(level=%d): got err=%v, want ErrInvalidLevel", bad, err)
		}
		enc := NewDictEncoder(bad)
		if _, err := enc.Encode(nil, src, d); !errors.Is(err, ErrInvalidLevel) {
			t.Errorf("DictEncoder.Encode(level=%d): got err=%v, want ErrInvalidLevel", bad, err)
		}
	}

	// Nil dict must delegate to standard Encode/Decode.
	encoded, err := EncodeDict(nil, src, LevelFastestSIMD, nil)
	if err != nil {
		t.Fatalf("EncodeDict(nil dict): %v", err)
	}
	decoded, err := DecodeDict(nil, encoded, nil)
	if err != nil {
		t.Fatalf("DecodeDict(nil dict): %v", err)
	}
	if !bytes.Equal(decoded, src) {
		t.Fatalf("nil dict round-trip mismatch")
	}
}

func TestDictCorruptInputs(t *testing.T) {
	d, _ := makeDictJSONCorpus(t, 16, 1024, 4096)
	src := makeDictJSONRecord(321, 1024)
	valid, err := EncodeDict(nil, src, LevelFastestSIMD, d)
	if err != nil {
		t.Fatalf("EncodeDict: %v", err)
	}

	dec := NewDictDecoder()

	// 1. Empty input.
	if _, err := dec.Decode(nil, nil, d); !errors.Is(err, ErrCorrupt) {
		t.Fatalf("empty input: got %v, want ErrCorrupt", err)
	}

	// 2. Truncated at every byte position from 2..len(valid)-1 (byte 0 alone is
	// the valid 0-byte uncompressed MinLZ block).
	for cut := 2; cut < len(valid); cut++ {
		if _, err := dec.Decode(nil, valid[:cut], d); err == nil {
			t.Fatalf("truncated at %d/%d unexpectedly succeeded", cut, len(valid))
		}
	}

	// 3. Oversized decoded length (> MaxBlockSize).
	var oversized []byte
	oversized = append(oversized, 0)
	oversized = binary.AppendUvarint(oversized, simdBlockType<<24|uint64(MaxBlockSize+1))
	oversized = append(oversized, simdChunkLimit, 0, 0)
	if _, err := dec.Decode(nil, oversized, d); !errors.Is(err, ErrTooLarge) {
		t.Fatalf("oversized block: got %v, want ErrTooLarge", err)
	}

	// 4. Corrupt varint in header (all continuation bits set).
	corruptVarint := []byte{0, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80}
	if _, err := dec.Decode(nil, corruptVarint, d); !errors.Is(err, ErrCorrupt) {
		t.Fatalf("corrupt varint: got %v, want ErrCorrupt", err)
	}

	// 5. Reserved block type.
	var badType []byte
	badType = append(badType, 0)
	badType = binary.AppendUvarint(badType, 2<<24|1024)
	badType = append(badType, 0, 0, 0)
	if _, err := dec.Decode(nil, badType, d); !errors.Is(err, ErrUnsupported) {
		t.Fatalf("reserved block type: got %v, want ErrUnsupported", err)
	}

	// 6. Non-MinLZ (Snappy-like) header byte != 0.
	if _, err := dec.Decode(nil, []byte{0x04, 'a', 'b', 'c', 'd'}, d); !errors.Is(err, ErrCorrupt) {
		t.Fatalf("non-MinLZ input: got %v, want ErrCorrupt", err)
	}

	// 7. Non-SIMD compressed MinLZ block rejected as ErrUnsupported.
	nonSIMD, err := Encode(nil, bytes.Repeat([]byte("abcdefgh"), 128), LevelFastest)
	if err != nil {
		t.Fatalf("Encode non-SIMD: %v", err)
	}
	if _, err := dec.Decode(nil, nonSIMD, d); !errors.Is(err, ErrUnsupported) {
		t.Fatalf("non-SIMD block: got %v, want ErrUnsupported", err)
	}

	// 8. Craft a SIMD dict block with an invalid offset symbol (0 and 176) -> ErrCorrupt.
	for _, badOffc := range []byte{0, 176, 255} {
		badBlock := craftRawSIMDDictBlock(256, []byte{0x10}, nil, []byte{badOffc}, nil, nil, nil)
		if _, err := dec.Decode(nil, badBlock, d); !errors.Is(err, ErrCorrupt) {
			t.Fatalf("bad offc=%d: got %v, want ErrCorrupt", badOffc, err)
		}
	}

	// 9. Craft a SIMD dict block with an escaped match (>32 bytes) whose offset
	// clamps below 32 on a 16-byte dictionary -> ErrCorrupt.
	smallDict, err := NewRawDict(bytes.Repeat([]byte("0123456789abcdef"), 1))
	if err != nil {
		t.Fatalf("NewRawDict(16): %v", err)
	}
	// tok = (33 << 2) | 0 (no literals, new offset, ml=33+esc); esc = 256-33 = 223;
	// offc = 175 (huge offset > dictLen=16, clamped to 16 < 32 -> st[3] = 1 -> ErrCorrupt).
	rawBits := make([]byte, 3) // 20 raw bits for offc=175
	clampedLong := craftRawSIMDDictBlock(256, []byte{(simdMaxLen + 1) << 2}, nil, []byte{175}, []byte{256 - 33}, rawBits, nil)
	if _, err := dec.Decode(nil, clampedLong, smallDict); !errors.Is(err, ErrCorrupt) {
		t.Fatalf("clamped long match: got %v, want ErrCorrupt", err)
	}

	// 10. Craft a SIMD dict block with offset > dictLen + pos and ml <= 32:
	// per SPEC_SIMD.md 4.3, offset clamps to current position and NEVER panics.
	// 8 ops of (ll=0, ml=32, offc=175) -> outputs 256 bytes cleanly.
	toks := bytes.Repeat([]byte{32 << 2}, 8)
	offcs := bytes.Repeat([]byte{175}, 8)
	raw20 := make([]byte, (8*20+7)/8)
	clampedShort := craftRawSIMDDictBlock(256, toks, nil, offcs, nil, raw20, nil)
	out, err := dec.Decode(nil, clampedShort, smallDict)
	if err != nil {
		t.Fatalf("clamped short match: unexpected err=%v", err)
	}
	if len(out) != 256 {
		t.Fatalf("clamped short match: got len=%d, want 256", len(out))
	}

	// 11. After all corrupt decodes, the same DictDecoder must still decode valid
	// blocks with d cleanly (proving cached dictBuf[:dictLen] was not corrupted).
	got, err := dec.Decode(nil, valid, d)
	if err != nil {
		t.Fatalf("post-corrupt valid Decode: %v", err)
	}
	if !bytes.Equal(got, src) {
		t.Fatalf("post-corrupt valid Decode mismatch")
	}
}

// craftRawSIMDDictBlock builds a minimal uncompressed-stream SIMD block for testing.
func craftRawSIMDDictBlock(decodedSize int, tok, ll, offc, esc, raw, lits []byte) []byte {
	var out []byte
	out = append(out, 0)
	out = binary.AppendUvarint(out, simdBlockType<<24|uint64(decodedSize))
	out = append(out, simdChunkLimit)
	lzStart := len(out)

	var recs []byte
	recs = append(recs, 0) // chunk flags: no delta, no flat
	addStream := func(b []byte) {
		out = append(out, b...)
		recs = binary.AppendUvarint(recs, uint64(len(b))<<3)
	}
	addStream(tok)
	addStream(ll)
	addStream(offc)
	addStream(esc)
	addStream(raw)

	out = append(out, recs...)
	out = appendRvarint(out, uint64(len(recs)))
	lzLen := len(out) - lzStart

	var litRecs []byte
	if len(lits) > 0 {
		out = append(out, lits...)
		litRecs = binary.AppendUvarint(litRecs, uint64(len(lits))<<3)
	}
	out = append(out, litRecs...)
	out = appendRvarint(out, uint64(len(litRecs)))
	out = appendRvarint(out, uint64(lzLen))
	return out
}

func TestDictConcurrentSharedDict(t *testing.T) {
	d, _ := makeDictJSONCorpus(t, 48, 1024, 16384)
	levels := []int{LevelSuperFastSIMD, LevelFastestSIMD, LevelBalancedSIMD, LevelSmallestSIMD}

	const goroutines = 8
	const iters = 40
	var wg sync.WaitGroup
	errCh := make(chan error, goroutines)

	for g := range goroutines {
		wg.Add(1)
		go func(gid int) {
			defer wg.Done()
			lv := levels[gid%len(levels)]
			enc := NewDictEncoder(lv)
			dec := NewDictDecoder()
			var eBuf, dBuf []byte
			for i := range iters {
				sz := 128 + ((gid*131 + i*97) % 4096)
				src := makeDictJSONRecord(int64(gid*10000+i), sz)
				var err error
				if i%2 == 0 {
					eBuf, err = enc.Encode(eBuf[:0], src, d)
					if err != nil {
						errCh <- fmt.Errorf("g=%d i=%d enc.Encode: %w", gid, i, err)
						return
					}
					dBuf, err = dec.Decode(dBuf[:0], eBuf, d)
					if err != nil {
						errCh <- fmt.Errorf("g=%d i=%d dec.Decode: %w", gid, i, err)
						return
					}
				} else {
					eBuf, err = EncodeDict(eBuf[:0], src, lv, d)
					if err != nil {
						errCh <- fmt.Errorf("g=%d i=%d EncodeDict: %w", gid, i, err)
						return
					}
					dBuf, err = DecodeDict(dBuf[:0], eBuf, d)
					if err != nil {
						errCh <- fmt.Errorf("g=%d i=%d DecodeDict: %w", gid, i, err)
						return
					}
				}
				if !bytes.Equal(dBuf, src) {
					errCh <- fmt.Errorf("g=%d i=%d round-trip mismatch", gid, i)
					return
				}
			}
		}(g)
	}
	wg.Wait()
	close(errCh)
	for err := range errCh {
		t.Fatal(err)
	}
}

func FuzzEncodeDecodeDict(f *testing.F) {
	seedDict := makeDictJSONRecord(1, 2048)
	seedSrc := makeDictJSONRecord(2, 512)
	f.Add(seedDict, seedSrc, byte(0))
	f.Add(seedDict[:16], seedSrc[:128], byte(1))
	f.Add(seedDict[:64], seedDict[:64], byte(2))
	f.Add(seedDict[:512], makeRandomBytes(7, 300), byte(3))

	levels := [4]int{LevelSuperFastSIMD, LevelFastestSIMD, LevelBalancedSIMD, LevelSmallestSIMD}

	f.Fuzz(func(t *testing.T, dictBytes, src []byte, lvSel byte) {
		if len(dictBytes) < minDictSize {
			return
		}
		if len(dictBytes) > 65536 {
			dictBytes = dictBytes[:65536]
		}
		if len(src) > 65536 {
			src = src[:65536]
		}
		d, err := NewRawDict(dictBytes)
		if err != nil {
			t.Fatalf("NewRawDict: %v", err)
		}
		lv := levels[lvSel&3]

		// 1. Round-trip encode/decode.
		encoded, err := EncodeDict(nil, src, lv, d)
		if err != nil {
			t.Fatalf("EncodeDict: %v", err)
		}
		decoded, err := DecodeDict(nil, encoded, d)
		if err != nil {
			t.Fatalf("DecodeDict: %v", err)
		}
		if !bytes.Equal(decoded, src) {
			t.Fatalf("round-trip mismatch: got %d bytes, want %d bytes", len(decoded), len(src))
		}

		// 2. Arbitrary bytes fed to DecodeDict must never panic.
		_, _ = DecodeDict(nil, src, d)
	})
}

func BenchmarkDictEncodeDecode(b *testing.B) {
	d, _ := makeDictJSONCorpus(b, 64, 2048, 32768)
	sizes := []int{256, 1024, 4096, 16384, 65536}
	levels := []struct {
		name  string
		level int
	}{
		{"SuperFastSIMD", LevelSuperFastSIMD},
		{"FastestSIMD", LevelFastestSIMD},
		{"BalancedSIMD", LevelBalancedSIMD},
		{"SmallestSIMD", LevelSmallestSIMD},
	}

	for _, sz := range sizes {
		src := makeDictJSONRecord(int64(700000+sz), sz)

		for _, lv := range levels {
			// Non-dict baseline for direct comparison.
			b.Run(fmt.Sprintf("NoDict/Encode/%s/%dB", lv.name, sz), func(b *testing.B) {
				dst := make([]byte, MaxEncodedLen(len(src)))
				out, err := Encode(dst[:0], src, lv.level)
				if err != nil {
					b.Fatal(err)
				}
				b.SetBytes(int64(len(src)))
				b.ReportMetric(float64(len(out)), "comp_B")
				b.ReportMetric(float64(len(src))/float64(len(out)), "ratio")
				b.ResetTimer()
				for range b.N {
					out, err = Encode(dst[:0], src, lv.level)
					if err != nil {
						b.Fatal(err)
					}
				}
			})

			b.Run(fmt.Sprintf("Dict/Encode/%s/%dB", lv.name, sz), func(b *testing.B) {
				enc := NewDictEncoder(lv.level)
				dst := make([]byte, MaxEncodedLen(len(src)))
				out, err := enc.Encode(dst[:0], src, d)
				if err != nil {
					b.Fatal(err)
				}
				b.SetBytes(int64(len(src)))
				b.ReportMetric(float64(len(out)), "comp_B")
				b.ReportMetric(float64(len(src))/float64(len(out)), "ratio")
				b.ResetTimer()
				for range b.N {
					out, err = enc.Encode(dst[:0], src, d)
					if err != nil {
						b.Fatal(err)
					}
				}
			})

			noDictComp, err := Encode(nil, src, lv.level)
			if err != nil {
				b.Fatal(err)
			}
			b.Run(fmt.Sprintf("NoDict/Decode/%s/%dB", lv.name, sz), func(b *testing.B) {
				dst := make([]byte, len(src))
				b.SetBytes(int64(len(src)))
				b.ResetTimer()
				for range b.N {
					_, err := Decode(dst[:0], noDictComp)
					if err != nil {
						b.Fatal(err)
					}
				}
			})

			dictComp, err := EncodeDict(nil, src, lv.level, d)
			if err != nil {
				b.Fatal(err)
			}
			b.Run(fmt.Sprintf("Dict/Decode/%s/%dB", lv.name, sz), func(b *testing.B) {
				dec := NewDictDecoder()
				dst := make([]byte, len(src))
				if _, err := dec.Decode(dst[:0], dictComp, d); err != nil {
					b.Fatal(err)
				}
				b.SetBytes(int64(len(src)))
				b.ResetTimer()
				for range b.N {
					_, err := dec.Decode(dst[:0], dictComp, d)
					if err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}
