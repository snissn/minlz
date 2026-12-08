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
	"fmt"
	"math/rand"
	"testing"
)

// makeBlueskyJSONRecord generates a deterministic Bluesky-shaped JSON payload
// of exactly targetSize bytes.
func makeBlueskyJSONRecord(rng *rand.Rand, targetSize int) []byte {
	var buf bytes.Buffer
	buf.Grow(targetSize + 512)
	langs := []string{"en", "ja", "pt", "es", "fr", "de"}
	collections := []string{
		"app.bsky.feed.post",
		"app.bsky.feed.like",
		"app.bsky.feed.repost",
		"app.bsky.graph.follow",
	}
	words := []string{
		"building", "distributed", "storage", "engine", "compression", "dictionary",
		"throughput", "latency", "snapshot", "index", "benchmark", "streaming",
		"federated", "protocol", "network", "timeline", "update", "release",
		"performance", "memory", "cache", "query", "vector", "schema",
	}
	for buf.Len() < targetSize {
		col := collections[rng.Intn(len(collections))]
		lang := langs[rng.Intn(len(langs))]
		did := fmt.Sprintf("did:plc:%08x%08x%08x", rng.Uint32(), rng.Uint32(), rng.Uint32())
		cid := fmt.Sprintf("bafyrei%08x%08x%08x%08x", rng.Uint32(), rng.Uint32(), rng.Uint32(), rng.Uint32())
		rkey := fmt.Sprintf("3k%010x", rng.Uint64()&0xffffffffff)
		sec := rng.Intn(60)
		ms := rng.Intn(1000)
		fmt.Fprintf(&buf, `{"$type":"%s","createdAt":"2026-04-01T12:%02d:%02d.%03dZ","langs":["%s"],"did":"%s","uri":"at://%s/%s/%s","cid":"%s","text":"`,
			col, rng.Intn(60), sec, ms, lang, did, did, col, rkey, cid)
		nWords := 6 + rng.Intn(12)
		for w := range nWords {
			if w > 0 {
				buf.WriteByte(' ')
			}
			buf.WriteString(words[rng.Intn(len(words))])
		}
		buf.WriteString(`","reply":{"root":{"cid":"`)
		fmt.Fprintf(&buf, "bafyrei%08x%08x", rng.Uint32(), rng.Uint32())
		buf.WriteString(`","uri":"at://`)
		buf.WriteString(did)
		buf.WriteString(`/app.bsky.feed.post/`)
		buf.WriteString(rkey)
		buf.WriteString(`"}}}`)
		buf.WriteByte('\n')
	}
	out := buf.Bytes()
	if len(out) > targetSize {
		out = out[:targetSize]
	}
	res := make([]byte, len(out))
	copy(res, out)
	return res
}

// BenchmarkDictCompare compares NoDict, Layer1 (Prefix), and Layer1+2
// (Prefix + Pre-trained Pivco Tables) across all SIMD levels on realistic
// Bluesky-shaped JSON payloads from 256 B to 256 KiB.
func BenchmarkDictCompare(b *testing.B) {
	const (
		trainCount = 256
		trainSize  = 2048
		dictTarget = 32 << 10
		numRecords = 32
	)

	trainRNG := rand.New(rand.NewSource(42))
	trainSamples := make([][]byte, trainCount)
	for i := range trainSamples {
		trainSamples[i] = makeBlueskyJSONRecord(trainRNG, trainSize)
	}

	dictL1, err := BuildDict(trainSamples, &BuildDictOptions{
		TargetSize:  dictTarget,
		TrainTables: false,
	})
	if err != nil {
		b.Fatalf("BuildDict(Layer1): %v", err)
	}
	dictL2, err := BuildDict(trainSamples, &BuildDictOptions{
		TargetSize:  dictTarget,
		TrainTables: true,
	})
	if err != nil {
		b.Fatalf("BuildDict(Layer1+2): %v", err)
	}

	sizes := []struct {
		name string
		size int
	}{
		{"256B", 256},
		{"1KiB", 1 << 10},
		{"4KiB", 4 << 10},
		{"16KiB", 16 << 10},
		{"64KiB", 64 << 10},
		{"256KiB", 256 << 10},
	}

	levels := []struct {
		name  string
		level int
	}{
		{"SuperFastSIMD", LevelSuperFastSIMD},
		{"FastestSIMD", LevelFastestSIMD},
		{"BalancedSIMD", LevelBalancedSIMD},
		{"SmallestSIMD", LevelSmallestSIMD},
	}

	modes := []struct {
		name string
		dict *Dict
	}{
		{"NoDict", nil},
		{"Layer1", dictL1},
		{"Layer1+2", dictL2},
	}

	for _, sz := range sizes {
		recRNG := rand.New(rand.NewSource(100000 + int64(sz.size)))
		records := make([][]byte, numRecords)
		for i := range records {
			records[i] = makeBlueskyJSONRecord(recRNG, sz.size)
		}

		b.Run(sz.name, func(b *testing.B) {
			for _, lv := range levels {
				b.Run(lv.name, func(b *testing.B) {
					for _, md := range modes {
						b.Run(md.name, func(b *testing.B) {
							enc := NewDictEncoder(lv.level)
							dec := NewDictDecoder()

							encoded := make([][]byte, len(records))
							var totalRaw, totalEnc int64
							decScratch := make([]byte, sz.size)

							for i, rec := range records {
								var comp []byte
								var err error
								if md.dict == nil {
									comp, err = Encode(nil, rec, lv.level)
								} else {
									comp, err = enc.Encode(nil, rec, md.dict)
								}
								if err != nil {
									b.Fatalf("encode %s/%s/%s: %v", sz.name, lv.name, md.name, err)
								}
								encoded[i] = comp
								totalRaw += int64(len(rec))
								totalEnc += int64(len(comp))

								var got []byte
								if md.dict == nil {
									got, err = Decode(decScratch[:0], comp)
								} else {
									got, err = dec.Decode(decScratch[:0], comp, md.dict)
								}
								if err != nil {
									b.Fatalf("decode %s/%s/%s: %v", sz.name, lv.name, md.name, err)
								}
								if !bytes.Equal(got, rec) {
									b.Fatalf("round-trip mismatch %s/%s/%s", sz.name, lv.name, md.name)
								}
							}

							avgBytes := float64(totalEnc) / float64(len(records))
							ratioPct := 100.0 * float64(totalEnc) / float64(totalRaw)

							b.Run("Encode", func(b *testing.B) {
								dst := make([]byte, MaxEncodedLen(sz.size))
								e := NewDictEncoder(lv.level)
								// Warm up internal buffers and hash tables before timing.
								if md.dict == nil {
									if _, err := Encode(dst[:0], records[0], lv.level); err != nil {
										b.Fatal(err)
									}
								} else {
									if _, err := e.Encode(dst[:0], records[0], md.dict); err != nil {
										b.Fatal(err)
									}
								}
								b.SetBytes(int64(sz.size))
								b.ReportAllocs()
								b.ResetTimer()
								for i := 0; i < b.N; i++ {
									rec := records[i%len(records)]
									var out []byte
									var err error
									if md.dict == nil {
										out, err = Encode(dst[:0], rec, lv.level)
									} else {
										out, err = e.Encode(dst[:0], rec, md.dict)
									}
									if err != nil {
										b.Fatal(err)
									}
									if len(out) == 0 {
										b.Fatal("empty output")
									}
								}
								b.ReportMetric(avgBytes, "bytes")
								b.ReportMetric(ratioPct, "ratio%")
							})

							b.Run("Decode", func(b *testing.B) {
								dst := make([]byte, sz.size)
								d := NewDictDecoder()
								// Warm up internal buffers and cached dictionary prefix/tables.
								if md.dict == nil {
									if _, err := Decode(dst[:0], encoded[0]); err != nil {
										b.Fatal(err)
									}
								} else {
									if _, err := d.Decode(dst[:0], encoded[0], md.dict); err != nil {
										b.Fatal(err)
									}
								}
								b.SetBytes(int64(sz.size))
								b.ReportAllocs()
								b.ResetTimer()
								for i := 0; i < b.N; i++ {
									idx := i % len(encoded)
									var out []byte
									var err error
									if md.dict == nil {
										out, err = Decode(dst[:0], encoded[idx])
									} else {
										out, err = d.Decode(dst[:0], encoded[idx], md.dict)
									}
									if err != nil {
										b.Fatal(err)
									}
									if len(out) != len(records[idx]) {
										b.Fatalf("decoded length = %d, want %d", len(out), len(records[idx]))
									}
								}
								b.ReportMetric(avgBytes, "bytes")
								b.ReportMetric(ratioPct, "ratio%")
							})
						})
					}
				})
			}
		})
	}
}
