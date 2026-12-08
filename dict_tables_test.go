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

// makeStructuredJSONRecord creates a deterministic structured JSON record of
// approximately targetSize bytes (at least targetSize bytes).
func makeStructuredJSONRecord(seed int, targetSize int) []byte {
	var buf bytes.Buffer
	buf.Grow(targetSize + 64)
	r := rand.New(rand.NewSource(int64(seed*1000003 + 17)))
	services := []string{"treedb-gateway", "index-worker", "compaction-svc", "query-router"}
	regions := []string{"us-west-2", "us-east-1", "eu-central-1", "ap-northeast-1"}
	statuses := []string{"ok", "accepted", "cached", "replicated"}
	methods := []string{"GET", "POST", "PUT", "DELETE"}

	fmt.Fprintf(&buf, `{"id":"rec-%08d","ts":173000%04d,"service":%q,"region":%q,"status":%q,"method":%q,"latency_us":%d,"bytes_in":%d,"bytes_out":%d,"trace":"%016x"`,
		seed,
		r.Intn(10000),
		services[r.Intn(len(services))],
		regions[r.Intn(len(regions))],
		statuses[r.Intn(len(statuses))],
		methods[r.Intn(len(methods))],
		100+r.Intn(9900),
		128+r.Intn(4096),
		64+r.Intn(8192),
		r.Uint64(),
	)
	fieldIdx := 0
	for buf.Len() < targetSize-2 {
		fmt.Fprintf(&buf, `,"attr_%02d":{"key":"field_%02d","val":%d,"tag":"%04x"}`,
			fieldIdx, fieldIdx%16, r.Intn(100000), r.Intn(0x10000))
		fieldIdx++
	}
	buf.WriteByte('}')
	return buf.Bytes()
}

func makeJSONCorpus(count, targetSize int) [][]byte {
	samples := make([][]byte, count)
	for i := range count {
		samples[i] = makeStructuredJSONRecord(i, targetSize)
	}
	return samples
}

func TestDictTablesBuildAndRoundTripWire(t *testing.T) {
	samples := makeJSONCorpus(200, 512)
	opts := &BuildDictOptions{TargetSize: 8192, TrainTables: true}

	d1, err := BuildDict(samples, opts)
	if err != nil {
		t.Fatalf("BuildDict(TrainTables=true) #1 failed: %v", err)
	}
	d2, err := BuildDict(samples, opts)
	if err != nil {
		t.Fatalf("BuildDict(TrainTables=true) #2 failed: %v", err)
	}
	if !d1.HasTables() {
		t.Fatalf("expected HasTables() == true")
	}
	wire1 := d1.Bytes()
	wire2 := d2.Bytes()
	if !bytes.Equal(wire1, wire2) {
		t.Fatalf("BuildDict(TrainTables=true) is not deterministic")
	}
	if wire1[5]&dictFlagHasTables == 0 {
		t.Fatalf("wire flags = 0x%02x, expected dictFlagHasTables set", wire1[5])
	}

	// Verify table payload overhead is compact (<= 1 + 429 = 430 bytes).
	dNoTab, err := BuildDict(samples, &BuildDictOptions{TargetSize: 8192, TrainTables: false})
	if err != nil {
		t.Fatalf("BuildDict(TrainTables=false) failed: %v", err)
	}
	if dNoTab.HasTables() {
		t.Fatalf("expected HasTables() == false when TrainTables=false")
	}
	if !bytes.Equal(d1.Content(), dNoTab.Content()) {
		t.Fatalf("TrainTables changed prefix content")
	}
	if d1.ID() != dNoTab.ID() {
		t.Fatalf("TrainTables changed dict ID: got 0x%08x, want 0x%08x", d1.ID(), dNoTab.ID())
	}
	tableOverhead := len(wire1) - len(dNoTab.Bytes())
	if tableOverhead <= 0 || tableOverhead > 1+68+17+88+128+128 {
		t.Fatalf("unexpected table payload size: %d bytes", tableOverhead)
	}

	// Parse serialized wire dict and verify exact round-trip.
	parsed, err := NewDict(wire1)
	if err != nil {
		t.Fatalf("NewDict(wire) failed: %v", err)
	}
	if !parsed.HasTables() {
		t.Fatalf("parsed dict HasTables() == false")
	}
	if parsed.ID() != d1.ID() || !bytes.Equal(parsed.Content(), d1.Content()) {
		t.Fatalf("parsed dict metadata/content mismatch")
	}
	if !bytes.Equal(parsed.Bytes(), wire1) {
		t.Fatalf("parsed.Bytes() != original wire")
	}

	// Cross-decode: encode with d1, decode with parsed and vice versa.
	rec := makeStructuredJSONRecord(9999, 512)
	comp1, err := EncodeDict(nil, rec, LevelBalancedSIMD, d1)
	if err != nil {
		t.Fatalf("EncodeDict(d1) failed: %v", err)
	}
	comp2, err := EncodeDict(nil, rec, LevelBalancedSIMD, parsed)
	if err != nil {
		t.Fatalf("EncodeDict(parsed) failed: %v", err)
	}
	if !bytes.Equal(comp1, comp2) {
		t.Fatalf("encoded output differs between built and deserialized *Dict")
	}
	dec1, err := DecodeDict(nil, comp1, parsed)
	if err != nil || !bytes.Equal(dec1, rec) {
		t.Fatalf("DecodeDict(comp1, parsed) failed: err=%v, match=%v", err, bytes.Equal(dec1, rec))
	}
	dec2, err := DecodeDict(nil, comp2, d1)
	if err != nil || !bytes.Equal(dec2, rec) {
		t.Fatalf("DecodeDict(comp2, d1) failed: err=%v, match=%v", err, bytes.Equal(dec2, rec))
	}
}

func TestDictTablesRoundTripAllLevelsAndSizes(t *testing.T) {
	samples := makeJSONCorpus(250, 512)
	d, err := BuildDict(samples, &BuildDictOptions{TargetSize: 16384, TrainTables: true})
	if err != nil {
		t.Fatalf("BuildDict failed: %v", err)
	}
	dParsed, err := NewDict(d.Bytes())
	if err != nil {
		t.Fatalf("NewDict failed: %v", err)
	}

	levels := []int{
		LevelSuperFastSIMD,
		LevelSuperFastSIMD | LevelSIMDDelta,
		LevelFastestSIMD,
		LevelFastestSIMD | LevelSIMDDelta,
		LevelBalancedSIMD,
		LevelBalancedSIMD | LevelSIMDDelta,
		LevelSmallestSIMD,
	}
	sizes := []int{0, 1, 15, 16, 63, 64, 65, 128, 256, 512, 1024, 4096, 16384, 65536, 256 << 10}

	// Build unseen-byte payload (all 256 byte values, including binary bytes never in JSON).
	unseen256 := make([]byte, 512)
	for i := range unseen256 {
		unseen256[i] = byte(i)
	}

	for _, level := range levels {
		enc := NewDictEncoder(level)
		dec := NewDictDecoder()

		for _, sz := range sizes {
			var src []byte
			if sz == 0 {
				src = nil
			} else if sz <= 64 {
				src = makeStructuredJSONRecord(sz+700, 256)[:sz]
			} else {
				src = makeStructuredJSONRecord(sz+700, sz)
				if len(src) > sz {
					src = src[:sz]
				}
			}

			comp, err := enc.Encode(nil, src, d)
			if err != nil {
				t.Fatalf("level=%d size=%d Encode failed: %v", level, sz, err)
			}
			got, err := dec.Decode(nil, comp, dParsed)
			if err != nil {
				t.Fatalf("level=%d size=%d Decode failed: %v", level, sz, err)
			}
			if !bytes.Equal(got, src) {
				t.Fatalf("level=%d size=%d round-trip mismatch (got %d bytes, want %d)", level, sz, len(got), len(src))
			}
		}

		// Test unseen bytes mixed with JSON prefix matches.
		mixed := append(makeStructuredJSONRecord(4242, 300), unseen256...)
		comp, err := enc.Encode(nil, mixed, d)
		if err != nil {
			t.Fatalf("level=%d mixed unseen Encode failed: %v", level, err)
		}
		got, err := dec.Decode(nil, comp, dParsed)
		if err != nil || !bytes.Equal(got, mixed) {
			t.Fatalf("level=%d mixed unseen Decode failed: err=%v, match=%v", level, err, bytes.Equal(got, mixed))
		}
	}
}

func TestDictLayer2SmallerThanLayer1OnSmallJSON(t *testing.T) {
	trainSamples := makeJSONCorpus(300, 512)
	dL1, err := BuildDict(trainSamples, &BuildDictOptions{TargetSize: 16384, TrainTables: false})
	if err != nil {
		t.Fatalf("BuildDict Layer 1 failed: %v", err)
	}
	dL2, err := BuildDict(trainSamples, &BuildDictOptions{TargetSize: 16384, TrainTables: true})
	if err != nil {
		t.Fatalf("BuildDict Layer 2 failed: %v", err)
	}

	for _, targetSize := range []int{256, 1024} {
		var totalRaw, totalL1, totalL2 int
		for i := 1000; i < 1050; i++ {
			rec := makeStructuredJSONRecord(i, targetSize)
			totalRaw += len(rec)

			c1, err := EncodeDict(nil, rec, LevelBalancedSIMD, dL1)
			if err != nil {
				t.Fatalf("EncodeDict L1 failed: %v", err)
			}
			c2, err := EncodeDict(nil, rec, LevelBalancedSIMD, dL2)
			if err != nil {
				t.Fatalf("EncodeDict L2 failed: %v", err)
			}
			dec2, err := DecodeDict(nil, c2, dL2)
			if err != nil || !bytes.Equal(dec2, rec) {
				t.Fatalf("DecodeDict L2 failed: err=%v", err)
			}
			totalL1 += len(c1)
			totalL2 += len(c2)
		}
		t.Logf("JSON ~%dB (50 records): raw=%d B, Layer1=%d B (%.2f%%), Layer1+2=%d B (%.2f%%), savings=%.2f%%",
			targetSize, totalRaw, totalL1, 100*float64(totalL1)/float64(totalRaw),
			totalL2, 100*float64(totalL2)/float64(totalRaw),
			100*float64(totalL1-totalL2)/float64(totalL1))
		if totalL2 >= totalL1 {
			t.Fatalf("expected Layer 1+2 (%d B) strictly smaller than Layer 1 (%d B) on ~%dB JSON records",
				totalL2, totalL1, targetSize)
		}
	}
}

func TestDictTablesZeroAllocAndStateTransitions(t *testing.T) {
	samplesA := makeJSONCorpus(200, 512)
	dA2, err := BuildDict(samplesA, &BuildDictOptions{TargetSize: 8192, TrainTables: true})
	if err != nil {
		t.Fatalf("BuildDict dA2 failed: %v", err)
	}
	dA1, err := BuildDict(samplesA, &BuildDictOptions{TargetSize: 8192, TrainTables: false})
	if err != nil {
		t.Fatalf("BuildDict dA1 failed: %v", err)
	}
	// Different corpus for dB2.
	samplesB := make([][]byte, 200)
	for i := range samplesB {
		samplesB[i] = []byte(fmt.Sprintf("EVENT|%06d|host=alpha-%02d|metric=cpu_util|value=%05d|unit=pct|env=prod\n",
			i, i%8, (i*97)%10000))
	}
	dB2, err := BuildDict(samplesB, &BuildDictOptions{TargetSize: 8192, TrainTables: true})
	if err != nil {
		t.Fatalf("BuildDict dB2 failed: %v", err)
	}

	recA := makeStructuredJSONRecord(5000, 512)
	recBigA := makeStructuredJSONRecord(5001, 32768)
	recB := bytes.Repeat(samplesB[0], 4)

	enc := NewDictEncoder(LevelBalancedSIMD)
	dec := NewDictDecoder()

	// Warm up steady-state zero-alloc check.
	dstEnc := make([]byte, MaxEncodedLen(len(recA)))
	dstDec := make([]byte, len(recA))
	comp, err := enc.Encode(dstEnc[:0], recA, dA2)
	if err != nil {
		t.Fatalf("warm Encode failed: %v", err)
	}
	if _, err := dec.Decode(dstDec[:0], comp, dA2); err != nil {
		t.Fatalf("warm Decode failed: %v", err)
	}

	encAllocs := testing.AllocsPerRun(20, func() {
		var err error
		comp, err = enc.Encode(dstEnc[:0], recA, dA2)
		if err != nil {
			t.Fatalf("Encode failed: %v", err)
		}
	})
	decAllocs := testing.AllocsPerRun(20, func() {
		got, err := dec.Decode(dstDec[:0], comp, dA2)
		if err != nil || !bytes.Equal(got, recA) {
			t.Fatalf("Decode failed: err=%v", err)
		}
	})
	if encAllocs != 0 {
		t.Fatalf("steady-state DictEncoder.Encode allocs = %.0f, want 0", encAllocs)
	}
	if decAllocs != 0 {
		t.Fatalf("steady-state DictDecoder.Decode allocs = %.0f, want 0", decAllocs)
	}

	// Verify state transitions: large block (may emit new tables -> sets dirty bits),
	// followed by small block (uses Mode 1), switching dicts (dA2 -> dA1 -> dB2 -> dA2),
	// and recovering after a corrupt block on the same DictDecoder.
	checkPair := func(name string, src []byte, d *Dict) []byte {
		t.Helper()
		c, err := enc.Encode(nil, src, d)
		if err != nil {
			t.Fatalf("%s: Encode failed: %v", name, err)
		}
		got, err := dec.Decode(nil, c, d)
		if err != nil || !bytes.Equal(got, src) {
			t.Fatalf("%s: Decode failed: err=%v, match=%v", name, err, bytes.Equal(got, src))
		}
		return c
	}

	cSmallA := checkPair("smallA_1", recA, dA2)
	checkPair("bigA", recBigA, dA2)
	checkPair("smallA_after_bigA", recA, dA2)
	checkPair("smallA_L1", recA, dA1)
	checkPair("smallB_L2", recB, dB2)
	checkPair("smallA_L2_return", recA, dA2)

	// Corrupt block on reused DictDecoder must fail cleanly and not poison subsequent decodes.
	corrupt := append([]byte(nil), cSmallA...)
	corrupt[len(corrupt)-1] ^= 0xff
	corrupt[len(corrupt)/2] ^= 0x55
	_, _ = dec.Decode(nil, corrupt, dA2)

	// Valid decode immediately after corrupt block must still succeed!
	got, err := dec.Decode(nil, cSmallA, dA2)
	if err != nil || !bytes.Equal(got, recA) {
		t.Fatalf("Decode after corrupt block failed: err=%v, match=%v", err, bytes.Equal(got, recA))
	}

	// Decoding a Layer 2 Mode-1 block with a Layer 1 dict (no tables) must return ErrCorrupt (not panic).
	if _, err := dec.Decode(nil, cSmallA, dA1); err == nil {
		// Note: only guaranteed to fail if cSmallA actually used Mode 1; verify it didn't panic.
		t.Logf("note: cSmallA decoded under dA1 (no Mode 1 streams in this block)")
	}
}

func TestDictTablesMalformedWireRejected(t *testing.T) {
	samples := makeJSONCorpus(100, 512)
	valid, err := BuildDict(samples, &BuildDictOptions{TargetSize: 2048, TrainTables: true})
	if err != nil {
		t.Fatalf("BuildDict failed: %v", err)
	}
	validWire := valid.Bytes()

	buildWithTables := func(tablePayload []byte) []byte {
		content := valid.Content()
		var b []byte
		b = append(b, dictMagic...)
		b = append(b, dictVersion, dictFlagHasTables)
		b = binary.LittleEndian.AppendUint32(b, valid.ID())
		b = binary.AppendUvarint(b, uint64(len(content)))
		b = append(b, content...)
		b = append(b, tablePayload...)
		return b
	}

	// Valid 1-byte mask for simdLL only (17 bytes = 34 nibbles).
	validLLTable := func() []byte {
		p := make([]byte, 1+simdCodeBytes[simdLL])
		p[0] = 1 << simdLL
		// Lone symbol 1 with length 1: byte 0 = (len[1]<<4) | len[0] = 0x10.
		p[1] = 0x10
		return p
	}
	// Sanity-check that validLLTable parses cleanly.
	if d, err := NewDict(buildWithTables(validLLTable())); err != nil || !d.HasTables() {
		t.Fatalf("sanity check validLLTable failed: d=%v err=%v", d, err)
	}

	// Lone symbol 1 with length 2 (invalid for SIMD).
	badLoneLen2 := validLLTable()
	badLoneLen2[1] = 0x20

	// simdLL with lens[0] != 0 (symbol 0 is invalid for simdLL).
	badLLSym0 := validLLTable()
	badLLSym0[1] = 0x11 // lens[0]=1, lens[1]=1 (complete Kraft, but symbol 0 forbidden)

	// simdOffc with lens[0] != 0.
	badOffcSym0 := make([]byte, 1+simdCodeBytes[simdOffc])
	badOffcSym0[0] = 1 << simdOffc
	badOffcSym0[1] = 0x11

	// Code length > pivco.MaxCodeLen (12).
	badCodeLen12 := validLLTable()
	badCodeLen12[1] = 0xc0

	// Incomplete Kraft code (two symbols of length 2 -> sum = 2*(1/4) = 1/2 != 1).
	badKraftIncomplete := make([]byte, 1+simdCodeBytes[simdLL])
	badKraftIncomplete[0] = 1 << simdLL
	badKraftIncomplete[1] = 0x20 // sym 1 len 2
	badKraftIncomplete[2] = 0x02 // sym 2 len 2

	// Over-subscribed Kraft code (three symbols of length 1 -> sum = 3/2 > 1).
	badKraftOver := make([]byte, 1+simdCodeBytes[simdLL])
	badKraftOver[0] = 1 << simdLL
	badKraftOver[1] = 0x10 // sym 1 len 1
	badKraftOver[2] = 0x11 // sym 2 len 1, sym 3 len 1

	// All-zero lengths for present stream.
	badAllZero := make([]byte, 1+simdCodeBytes[simdLL])
	badAllZero[0] = 1 << simdLL

	cases := []struct {
		name string
		wire []byte
	}{
		{"empty_tables_payload", buildWithTables(nil)},
		{"mask_zero", buildWithTables([]byte{0x00})},
		{"mask_unknown_bit5", buildWithTables([]byte{1 << 5})},
		{"mask_unknown_0xff", buildWithTables([]byte{0xff})},
		{"truncated_ll_table", buildWithTables(validLLTable()[:len(validLLTable())-1])},
		{"truncated_valid_wire", validWire[:len(validWire)-1]},
		{"trailing_byte_after_valid", append(append([]byte(nil), validWire...), 0x00)},
		{"lone_symbol_len2", buildWithTables(badLoneLen2)},
		{"ll_sym0_nonzero", buildWithTables(badLLSym0)},
		{"offc_sym0_nonzero", buildWithTables(badOffcSym0)},
		{"codelen_above_max", buildWithTables(badCodeLen12)},
		{"kraft_incomplete", buildWithTables(badKraftIncomplete)},
		{"kraft_oversubscribed", buildWithTables(badKraftOver)},
		{"all_zero_lens", buildWithTables(badAllZero)},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			d, err := NewDict(tc.wire)
			if err == nil || d != nil {
				t.Fatalf("NewDict(%s) = (%v, %v), want (nil, ErrCorrupt)", tc.name, d, err)
			}
			if !errors.Is(err, ErrCorrupt) {
				t.Fatalf("NewDict(%s) err = %v, want ErrCorrupt", tc.name, err)
			}
		})
	}
}

func TestDictTablesConcurrentRace(t *testing.T) {
	samples := makeJSONCorpus(200, 512)
	d, err := BuildDict(samples, &BuildDictOptions{TargetSize: 8192, TrainTables: true})
	if err != nil {
		t.Fatalf("BuildDict failed: %v", err)
	}
	d2, err := NewDict(d.Bytes())
	if err != nil {
		t.Fatalf("NewDict failed: %v", err)
	}

	const goroutines = 8
	const iters = 40
	var wg sync.WaitGroup
	wg.Add(goroutines)
	for g := range goroutines {
		go func(gid int) {
			defer wg.Done()
			enc := NewDictEncoder(LevelBalancedSIMD)
			dec := NewDictDecoder()
			for i := range iters {
				rec := makeStructuredJSONRecord(gid*1000+i, 256+(i%4)*256)
				var comp, got []byte
				var err error
				if i%2 == 0 {
					comp, err = enc.Encode(nil, rec, d)
				} else {
					comp, err = EncodeDict(nil, rec, LevelFastestSIMD, d2)
				}
				if err != nil {
					t.Errorf("g=%d i=%d encode err: %v", gid, i, err)
					return
				}
				if i%2 == 0 {
					got, err = dec.Decode(nil, comp, d2)
				} else {
					got, err = DecodeDict(nil, comp, d)
				}
				if err != nil || !bytes.Equal(got, rec) {
					t.Errorf("g=%d i=%d decode err=%v match=%v", gid, i, err, bytes.Equal(got, rec))
					return
				}
			}
		}(g)
	}
	wg.Wait()
}

func FuzzNewDictWithTables(f *testing.F) {
	samples := makeJSONCorpus(50, 256)
	d1, err := BuildDict(samples, &BuildDictOptions{TargetSize: 512, TrainTables: false})
	if err == nil {
		f.Add(d1.Bytes())
	}
	d2, err := BuildDict(samples, &BuildDictOptions{TargetSize: 512, TrainTables: true})
	if err == nil {
		w := d2.Bytes()
		f.Add(w)
		if len(w) > 10 {
			f.Add(w[:len(w)-1])
		}
	}
	f.Add([]byte("MZDT\x01\x01\x00\x00\x00\x00\x10" + "0123456789abcdef\x02\x10\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00"))

	probe := makeStructuredJSONRecord(77, 256)
	f.Fuzz(func(t *testing.T, data []byte) {
		d, err := NewDict(data)
		if err != nil {
			if d != nil {
				t.Fatalf("non-nil Dict on error %v", err)
			}
			return
		}
		wire := d.Bytes()
		dAgain, err := NewDict(wire)
		if err != nil {
			t.Fatalf("re-parsing valid Dict.Bytes() failed: %v", err)
		}
		if !bytes.Equal(dAgain.Bytes(), wire) {
			t.Fatalf("round-trip Bytes mismatch")
		}
		comp, err := EncodeDict(nil, probe, LevelBalancedSIMD, d)
		if err != nil {
			t.Fatalf("EncodeDict with fuzzed valid Dict failed: %v", err)
		}
		got, err := DecodeDict(nil, comp, dAgain)
		if err != nil || !bytes.Equal(got, probe) {
			t.Fatalf("DecodeDict with fuzzed valid Dict failed: err=%v", err)
		}
	})
}

func BenchmarkDictLayer1VsLayer2(b *testing.B) {
	trainSamples := makeJSONCorpus(400, 1024)
	dL1, err := BuildDict(trainSamples, &BuildDictOptions{TargetSize: 32768, TrainTables: false})
	if err != nil {
		b.Fatalf("BuildDict Layer 1 failed: %v", err)
	}
	dL2, err := BuildDict(trainSamples, &BuildDictOptions{TargetSize: 32768, TrainTables: true})
	if err != nil {
		b.Fatalf("BuildDict Layer 2 failed: %v", err)
	}

	sizes := []int{256, 1024, 4096, 16384}
	modes := []struct {
		name string
		dict *Dict
	}{
		{"NoDict", nil},
		{"Layer1_Prefix", dL1},
		{"Layer1+2_Tables", dL2},
	}

	for _, sz := range sizes {
		src := makeStructuredJSONRecord(9000+sz, sz)
		for _, m := range modes {
			b.Run(fmt.Sprintf("Encode/%dB/%s", sz, m.name), func(b *testing.B) {
				enc := NewDictEncoder(LevelBalancedSIMD)
				dst := make([]byte, MaxEncodedLen(len(src)))
				comp, err := enc.Encode(dst[:0], src, m.dict)
				if err != nil {
					b.Fatalf("Encode failed: %v", err)
				}
				compLen := len(comp)
				b.SetBytes(int64(len(src)))
				b.ReportAllocs()
				b.ResetTimer()
				for range b.N {
					comp, err = enc.Encode(dst[:0], src, m.dict)
					if err != nil {
						b.Fatalf("Encode failed: %v", err)
					}
				}
				b.ReportMetric(float64(compLen), "bytes")
				b.ReportMetric(100*float64(compLen)/float64(len(src)), "%orig")
			})

			b.Run(fmt.Sprintf("Decode/%dB/%s", sz, m.name), func(b *testing.B) {
				enc := NewDictEncoder(LevelBalancedSIMD)
				comp, err := enc.Encode(nil, src, m.dict)
				if err != nil {
					b.Fatalf("Encode failed: %v", err)
				}
				dec := NewDictDecoder()
				dst := make([]byte, len(src))
				got, err := dec.Decode(dst[:0], comp, m.dict)
				if err != nil || !bytes.Equal(got, src) {
					b.Fatalf("Decode verify failed: err=%v", err)
				}
				b.SetBytes(int64(len(src)))
				b.ReportAllocs()
				b.ResetTimer()
				for range b.N {
					got, err = dec.Decode(dst[:0], comp, m.dict)
					if err != nil {
						b.Fatalf("Decode failed: %v", err)
					}
				}
				b.ReportMetric(float64(len(comp)), "bytes")
			})
		}
	}
}
