package catboost_test

import (
	"errors"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	catboost "github.com/catboost-go/catboost-go"
)

func TestEnumStringersAndSetPredictionTypeVariants(t *testing.T) {
	wantPredNames := map[catboost.PredictionType]string{
		catboost.RawFormulaVal:       "RawFormulaVal",
		catboost.Exponent:            "Exponent",
		catboost.RMSEWithUncertainty: "RMSEWithUncertainty",
		catboost.Probability:         "Probability",
		catboost.Class:               "Class",
		catboost.MultiProbability:    "MultiProbability",
		catboost.PredictionType(999): "PredictionType(999)",
	}
	for pt, want := range wantPredNames {
		if got := pt.String(); got != want {
			t.Fatalf("PredictionType(%d).String() = %q, want %q", int(pt), got, want)
		}
	}

	if got := catboost.EvaluatorCPU.String(); got != "CPU" {
		t.Fatalf("EvaluatorCPU.String() = %q", got)
	}
	if got := catboost.EvaluatorGPU.String(); got != "GPU" {
		t.Fatalf("EvaluatorGPU.String() = %q", got)
	}
	if got := catboost.EvaluatorType(42).String(); got != "EvaluatorType(42)" {
		t.Fatalf("EvaluatorType(42).String() = %q", got)
	}

	g := loadGolden(t)
	m, err := catboost.LoadFromFile(filepath.Join("testdata", g.CatClf.File))
	if err != nil {
		t.Fatalf("LoadFromFile: %v", err)
	}
	defer m.Close()

	for _, name := range []string{"RawFormulaVal", "Exponent", "Probability", "Class", "MultiProbability"} {
		if err := m.SetPredictionTypeString(name); err != nil {
			t.Fatalf("SetPredictionTypeString(%q): %v", name, err)
		}
		if m.PredictionType().String() != name {
			t.Fatalf("PredictionType() after %q = %q", name, m.PredictionType().String())
		}
	}
	if err := m.SetPredictionTypeString("InvalidPredictionMode"); !errors.Is(err, catboost.ErrSetPredictionType) {
		t.Fatalf("SetPredictionTypeString(invalid): got %v, want ErrSetPredictionType", err)
	}

	unc, err := catboost.LoadFromFile(filepath.Join("testdata", g.UncertaintyReg.File))
	if err != nil {
		t.Fatalf("LoadFromFile(uncertainty): %v", err)
	}
	defer unc.Close()
	if err := unc.SetPredictionTypeString("RMSEWithUncertainty"); err != nil {
		t.Fatalf("SetPredictionTypeString(RMSEWithUncertainty): %v", err)
	}
	if unc.PredictionType() != catboost.RMSEWithUncertainty || unc.PredictionDimensionsCount() != 2 {
		t.Fatalf("unexpected uncertainty state: type=%v dims=%d", unc.PredictionType(), unc.PredictionDimensionsCount())
	}

	// EnableGPU either succeeds (if CUDA library/device is present) or returns ErrEnableGPU cleanly.
	if gpuErr := m.EnableGPU(0); gpuErr != nil && !errors.Is(gpuErr, catboost.ErrEnableGPU) {
		t.Fatalf("EnableGPU(0): got unexpected error %v", gpuErr)
	}
}

func TestClosedModelAndValidationEdgeCases(t *testing.T) {
	g := loadGolden(t)

	// 1. All methods on a closed model must return ErrModelClosed (or false/"" for metadata lookups).
	closedModel, err := catboost.LoadFromFile(filepath.Join("testdata", g.FloatReg.File))
	if err != nil {
		t.Fatalf("LoadFromFile: %v", err)
	}
	if err := closedModel.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}

	if err := closedModel.SetPredictionType(catboost.RawFormulaVal); !errors.Is(err, catboost.ErrModelClosed) {
		t.Fatalf("closed SetPredictionType: %v", err)
	}
	if err := closedModel.SetPredictionTypeString("RawFormulaVal"); !errors.Is(err, catboost.ErrModelClosed) {
		t.Fatalf("closed SetPredictionTypeString: %v", err)
	}
	if _, err := closedModel.SupportedEvaluatorTypes(); !errors.Is(err, catboost.ErrModelClosed) {
		t.Fatalf("closed SupportedEvaluatorTypes: %v", err)
	}
	if err := closedModel.EnableGPU(0); !errors.Is(err, catboost.ErrModelClosed) {
		t.Fatalf("closed EnableGPU: %v", err)
	}
	if _, err := closedModel.FloatFeatureIndices(); !errors.Is(err, catboost.ErrModelClosed) {
		t.Fatalf("closed FloatFeatureIndices: %v", err)
	}
	if _, err := closedModel.CatFeatureIndices(); !errors.Is(err, catboost.ErrModelClosed) {
		t.Fatalf("closed CatFeatureIndices: %v", err)
	}
	if _, err := closedModel.TextFeatureIndices(); !errors.Is(err, catboost.ErrModelClosed) {
		t.Fatalf("closed TextFeatureIndices: %v", err)
	}
	if _, err := closedModel.EmbeddingFeatureIndices(); !errors.Is(err, catboost.ErrModelClosed) {
		t.Fatalf("closed EmbeddingFeatureIndices: %v", err)
	}
	if closedModel.HasMetadataKey(catboost.MetaModelGUID) {
		t.Fatal("closed HasMetadataKey returned true")
	}
	if v := closedModel.InfoValue(catboost.MetaModelGUID); v != "" {
		t.Fatalf("closed InfoValue returned %q", v)
	}
	if err := closedModel.PredictFlatStaged(1, []float32{1, 2, 3, 4}, 0, 1, make([]float64, 1)); !errors.Is(err, catboost.ErrModelClosed) {
		t.Fatalf("closed PredictFlatStaged: %v", err)
	}

	// 2. Zero-count index queries & empty metadata key lookups on open models.
	fm, err := catboost.LoadFromFile(filepath.Join("testdata", g.FloatReg.File))
	if err != nil {
		t.Fatalf("LoadFromFile(float): %v", err)
	}
	defer fm.Close()

	if idx, err := fm.TextFeatureIndices(); err != nil || len(idx) != 0 {
		t.Fatalf("TextFeatureIndices on float_reg: idx=%v err=%v", idx, err)
	}
	if idx, err := fm.EmbeddingFeatureIndices(); err != nil || len(idx) != 0 {
		t.Fatalf("EmbeddingFeatureIndices on float_reg: idx=%v err=%v", idx, err)
	}
	_ = fm.HasMetadataKey("")
	_, _ = fm.LookupInfoValue("")

	// PredictFlat / PredictFlatStaged validation branches on float-only model.
	if err := fm.PredictFlat(1, []float32{1, 2, 3, 4}, []int32{123}, make([]float64, 1)); !errors.Is(err, catboost.ErrInvalidBatch) {
		t.Fatalf("PredictFlat unexpected cat hashes: %v", err)
	}
	if err := fm.PredictFlatStaged(-1, nil, 0, 1, nil); !errors.Is(err, catboost.ErrInvalidBatch) {
		t.Fatalf("PredictFlatStaged(-1): %v", err)
	}
	if err := fm.PredictFlatStaged(0, nil, 0, 1, nil); err != nil {
		t.Fatalf("PredictFlatStaged(0): %v", err)
	}
	if err := fm.PredictFlatStaged(1, []float32{1, 2, 3, 4}, 0, 999, make([]float64, 1)); !errors.Is(err, catboost.ErrInvalidBatch) {
		t.Fatalf("PredictFlatStaged(bad treeEnd): %v", err)
	}
	if err := fm.PredictFlatStaged(1, []float32{1, 2}, 0, 2, make([]float64, 1)); !errors.Is(err, catboost.ErrInvalidBatch) {
		t.Fatalf("PredictFlatStaged(bad floats): %v", err)
	}
	if err := fm.PredictFlatStaged(2, make([]float32, 8), 0, 2, make([]float64, 1)); !errors.Is(err, catboost.ErrOutputBufferTooSmall) {
		t.Fatalf("PredictFlatStaged(small dst): %v", err)
	}
	// Large batch (> 256 docs) on PredictFlatStaged exercises heap row allocation in C.
	bigStagedDst := make([]float64, 300)
	if err := fm.PredictFlatStaged(300, make([]float32, 300*4), 0, 4, bigStagedDst); err != nil {
		t.Fatalf("PredictFlatStaged(300): %v", err)
	}

	// Matrix validation branches on float_reg (unexpected cats / texts / embeddings / row lengths).
	if _, err := fm.Predict([][]float32{{1, 2}}, nil); !errors.Is(err, catboost.ErrInvalidBatch) {
		t.Fatalf("Predict(wrong float cols): %v", err)
	}
	if _, err := fm.Predict([][]float32{{1, 2, 3, 4}}, [][]string{{}, {}}); !errors.Is(err, catboost.ErrInvalidBatch) {
		t.Fatalf("Predict(mismatched empty cat batch len): %v", err)
	}
	if _, err := fm.Predict([][]float32{{1, 2, 3, 4}}, [][]string{{"unexpected"}}); !errors.Is(err, catboost.ErrInvalidBatch) {
		t.Fatalf("Predict(unexpected cat col): %v", err)
	}
	if _, err := fm.PredictText([][]float32{{1, 2, 3, 4}}, nil, [][]string{{"unexpected_txt"}}); !errors.Is(err, catboost.ErrInvalidBatch) {
		t.Fatalf("PredictText(unexpected text): %v", err)
	}
	if _, err := fm.PredictEmbeddings([][]float32{{1, 2, 3, 4}}, nil, nil, [][][]float32{{{1.0}}}); !errors.Is(err, catboost.ErrInvalidBatch) {
		t.Fatalf("PredictEmbeddings(unexpected emb): %v", err)
	}
	if _, err := fm.PredictEmbeddings([][]float32{{1, 2, 3, 4}}, nil, nil, [][][]float32{{}, {}}); !errors.Is(err, catboost.ErrInvalidBatch) {
		t.Fatalf("PredictEmbeddings(mismatched empty emb rows): %v", err)
	}
	if _, err := fm.PredictSingle(nil, nil); !errors.Is(err, catboost.ErrInvalidBatch) {
		t.Fatalf("PredictSingle(nil,nil) on 4-float model: %v", err)
	}

	// 3. Cat-only model edge cases (0 float features).
	co, err := catboost.LoadFromFile(filepath.Join("testdata", g.CatOnly.File))
	if err != nil {
		t.Fatalf("LoadFromFile(cat_only): %v", err)
	}
	defer co.Close()

	if idx, err := co.FloatFeatureIndices(); err != nil || len(idx) != 0 {
		t.Fatalf("FloatFeatureIndices on cat_only: idx=%v err=%v", idx, err)
	}
	if _, err := co.PredictSingle(nil, g.CatOnly.Cats[0]); err != nil {
		t.Fatalf("PredictSingle on cat_only: %v", err)
	}
	if _, err := co.Predict([][]float32{{1.0}}, g.CatOnly.Cats[:1]); !errors.Is(err, catboost.ErrInvalidBatch) {
		t.Fatalf("Predict unexpected float on cat_only: %v", err)
	}
	if _, err := co.Predict([][]float32{{}, {}}, g.CatOnly.Cats[:1]); !errors.Is(err, catboost.ErrInvalidBatch) {
		t.Fatalf("Predict mismatched float rows on cat_only: %v", err)
	}
	if _, err := co.Predict(nil, [][]string{{"only_one_cat"}}); !errors.Is(err, catboost.ErrInvalidBatch) {
		t.Fatalf("Predict wrong cat cols: %v", err)
	}
	if err := co.PredictFlat(1, nil, []int32{1}, make([]float64, 1)); !errors.Is(err, catboost.ErrInvalidBatch) {
		t.Fatalf("PredictFlat wrong cat hash count: %v", err)
	}
	if err := co.PredictFlatStaged(1, nil, 0, 1, make([]float64, 1)); !errors.Is(err, catboost.ErrInvalidBatch) {
		t.Fatalf("PredictFlatStaged on cat model: %v", err)
	}

	// 4. Text & Embedding validation branches + ReshapePredictions error.
	tm, err := catboost.LoadFromFile(filepath.Join("testdata", g.TextClf.File))
	if err != nil {
		t.Fatalf("LoadFromFile(text): %v", err)
	}
	defer tm.Close()
	if err := tm.PredictFlat(1, []float32{0.5}, []int32{1}, make([]float64, 1)); !errors.Is(err, catboost.ErrInvalidBatch) {
		t.Fatalf("PredictFlat on text model: %v", err)
	}
	if _, err := tm.PredictText([][]float32{{0.5}}, [][]string{{"prod"}, {"extra"}}, [][]string{{"hi"}}); !errors.Is(err, catboost.ErrInvalidBatch) {
		t.Fatalf("PredictText mismatched cat rows: %v", err)
	}

	em, err := catboost.LoadFromFile(filepath.Join("testdata", g.EmbReg.File))
	if err != nil {
		t.Fatalf("LoadFromFile(emb): %v", err)
	}
	defer em.Close()
	if _, err := em.PredictEmbeddings([][]float32{{0.5}}, nil, nil, nil); !errors.Is(err, catboost.ErrInvalidBatch) {
		t.Fatalf("PredictEmbeddings nil embs: %v", err)
	}
	if _, err := em.PredictEmbeddings([][]float32{{0.5}}, nil, nil, [][][]float32{{}}); !errors.Is(err, catboost.ErrInvalidBatch) {
		t.Fatalf("PredictEmbeddings wrong emb feature count: %v", err)
	}
	if _, err := em.PredictEmbeddings([][]float32{{0.5}}, nil, nil, [][][]float32{{{}}}); !errors.Is(err, catboost.ErrInvalidBatch) {
		t.Fatalf("PredictEmbeddings empty emb vector: %v", err)
	}
	if _, err := em.PredictEmbeddings(
		[][]float32{{0.5}, {0.2}},
		nil,
		nil,
		[][][]float32{{{1, 2, 3, 4}}, {{1, 2}}},
	); !errors.Is(err, catboost.ErrInvalidBatch) {
		t.Fatalf("PredictEmbeddings inconsistent emb dims: %v", err)
	}

	mc, err := catboost.LoadFromFile(filepath.Join("testdata", g.Multiclass.File))
	if err != nil {
		t.Fatalf("LoadFromFile(multiclass): %v", err)
	}
	defer mc.Close()
	if _, err := mc.ReshapePredictions([]float64{1, 2, 3, 4}); !errors.Is(err, catboost.ErrInvalidBatch) {
		t.Fatalf("ReshapePredictions non-divisible slice: %v", err)
	}
}

func TestHighLevelSingleAllocContract(t *testing.T) {
	g := loadGolden(t)

	fm, err := catboost.LoadFromFile(filepath.Join("testdata", g.FloatReg.File))
	if err != nil {
		t.Fatal(err)
	}
	defer fm.Close()

	cm, err := catboost.LoadFromFile(filepath.Join("testdata", g.CatClf.File))
	if err != nil {
		t.Fatal(err)
	}
	defer cm.Close()

	tm, err := catboost.LoadFromFile(filepath.Join("testdata", g.TextClf.File))
	if err != nil {
		t.Fatal(err)
	}
	defer tm.Close()

	em, err := catboost.LoadFromFile(filepath.Join("testdata", g.EmbReg.File))
	if err != nil {
		t.Fatal(err)
	}
	defer em.Close()

	cases := []struct {
		name string
		fn   func() error
	}{
		{"FloatOnly.Predict", func() error { _, e := fm.Predict(g.FloatReg.Floats, nil); return e }},
		{"FloatOnly.PredictSingle", func() error { _, e := fm.PredictSingle(g.FloatReg.Floats[0], nil); return e }},
		{"FloatCat.Predict", func() error { _, e := cm.Predict(g.CatClf.Floats, g.CatClf.Cats); return e }},
		{"FloatCat.PredictStaged", func() error { _, e := cm.PredictStaged(g.CatClf.Floats, g.CatClf.Cats, 1, 7); return e }},
		{"FloatCat.PredictSingle", func() error { _, e := cm.PredictSingle(g.CatClf.Floats[0], g.CatClf.Cats[0]); return e }},
		{"Text.PredictText", func() error { _, e := tm.PredictText(g.TextClf.Floats, g.TextClf.Cats, g.TextClf.Texts); return e }},
		{"Text.PredictTextStaged", func() error {
			_, e := tm.PredictTextStaged(g.TextClf.Floats, g.TextClf.Cats, g.TextClf.Texts, 0, 5)
			return e
		}},
		{"Text.PredictSingleText", func() error {
			_, e := tm.PredictSingleText(g.TextClf.Floats[0], g.TextClf.Cats[0], g.TextClf.Texts[0])
			return e
		}},
		{"Emb.PredictEmbeddings", func() error { _, e := em.PredictEmbeddings(g.EmbReg.Floats, nil, nil, g.EmbReg.Embeddings); return e }},
		{"Emb.PredictEmbeddingsStaged", func() error {
			_, e := em.PredictEmbeddingsStaged(g.EmbReg.Floats, nil, nil, g.EmbReg.Embeddings, 0, 6)
			return e
		}},
	}

	for _, tc := range cases {
		allocs := testing.AllocsPerRun(100, func() {
			if err := tc.fn(); err != nil {
				t.Fatalf("%s: %v", tc.name, err)
			}
		})
		// Under -race, Go's sync.Pool.Put intentionally drops 1 in 4 items (src/sync/pool.go).
		if !raceEnabled && allocs != 1 {
			t.Fatalf("%s allocated %.2f allocs/op, want exactly 1 (returned []float64 slice only)", tc.name, allocs)
		}
	}
}

func TestHashBatchEdgeCasesAndHeapFallback(t *testing.T) {
	_ = catboost.HashCatFeature("")
	if out := catboost.HashCatFeatures(nil, nil); len(out) != 0 {
		t.Fatalf("HashCatFeatures(nil,nil): %v", out)
	}
	buf := make([]int32, 4)
	if out := catboost.HashCatFeatures([]string{}, buf); len(out) != 0 {
		t.Fatalf("HashCatFeatures(empty,buf): %v", out)
	}

	// 80 strings (> 64 pooledHashCount and > 1024 bytes) exercises the heap fallback in HashCatFeatures.
	many := make([]string, 80)
	for i := range many {
		many[i] = strings.Repeat("category_segment_", 2) + string(rune('A'+(i%26)))
	}
	got := catboost.HashCatFeatures(many, nil)
	if len(got) != len(many) {
		t.Fatalf("got %d hashes, want %d", len(got), len(many))
	}
	for i, s := range many {
		if want := catboost.HashCatFeature(s); got[i] != want {
			t.Fatalf("hash[%d]: got %d, want %d", i, got[i], want)
		}
	}
}

func TestLoaderSubprocessInitializationPaths(t *testing.T) {
	if mode := os.Getenv("CB_TEST_LOADER_SUBPROC"); mode != "" {
		validLib := os.Getenv("CB_TEST_VALID_LIB")
		switch mode {
		case "bad_env":
			_, err := catboost.LoadFromBuffer([]byte("dummy"))
			if !errors.Is(err, catboost.ErrLibraryLoad) {
				t.Fatalf("expected ErrLibraryLoad, got %v", err)
			}
		case "set_shared_path":
			catboost.SetSharedLibraryPath(validLib)
			h := catboost.HashCatFeature("test_cat")
			if h == 0 {
				t.Fatal("unexpected zero hash")
			}
			if catboost.LoadedLibraryPath() != validLib {
				t.Fatalf("LoadedLibraryPath() = %q, want %q", catboost.LoadedLibraryPath(), validLib)
			}
		case "explicit_init":
			if err := catboost.Init("/definitely/missing/libcatboostmodel.so"); !errors.Is(err, catboost.ErrLibraryLoad) {
				t.Fatalf("expected ErrLibraryLoad on bad Init, got %v", err)
			}
			if err := catboost.Init(validLib); err != nil {
				t.Fatalf("Init(validLib) after failed Init: %v", err)
			}
			if err := catboost.Init(validLib); err != nil {
				t.Fatalf("idempotent Init(validLib): %v", err)
			}
			// Calling SetSharedLibraryPath after Init is a safe no-op.
			catboost.SetSharedLibraryPath("/ignored/after/init")
		}
		return
	}

	if err := catboost.Init(""); err != nil {
		t.Fatalf("Init: %v", err)
	}
	validLib := catboost.LoadedLibraryPath()
	// Also exercise no-op SetSharedLibraryPath in main test process after loaderReady=true.
	catboost.SetSharedLibraryPath("/ignored/path")

	for _, mode := range []string{"bad_env", "set_shared_path", "explicit_init"} {
		t.Run(mode, func(t *testing.T) {
			cmd := exec.Command(os.Args[0], "-test.run=^TestLoaderSubprocessInitializationPaths$")
			env := make([]string, 0, len(os.Environ())+3)
			for _, kv := range os.Environ() {
				if !strings.HasPrefix(kv, catboost.LibraryEnvVar+"=") {
					env = append(env, kv)
				}
			}
			env = append(env, "CB_TEST_LOADER_SUBPROC="+mode, "CB_TEST_VALID_LIB="+validLib)
			if mode == "bad_env" {
				env = append(env, catboost.LibraryEnvVar+"=/nonexistent/path/libcatboostmodel.so")
			}
			cmd.Env = env
			out, err := cmd.CombinedOutput()
			if err != nil {
				t.Fatalf("subprocess %s failed: %v\n%s", mode, err, string(out))
			}
		})
	}
}

func FuzzHashCatFeature(f *testing.F) {
	f.Add("")
	f.Add("express")
	f.Add("1234567890")
	f.Add("категория-utf8-🚀")

	f.Fuzz(func(t *testing.T, s string) {
		single := catboost.HashCatFeature(s)
		batch := catboost.HashCatFeatures([]string{s, "", s}, nil)
		if len(batch) != 3 || batch[0] != single || batch[2] != single {
			t.Fatalf("batch=%v single=%d for %q", batch, single, s)
		}
	})
}

func FuzzPredictFlatVsPredictParity(f *testing.F) {
	f.Add(float32(0.5), float32(-1.0), float32(0.0), "eu", "ent")
	f.Add(float32(math.NaN()), float32(1e6), float32(-1e-6), "", "free")
	f.Add(float32(-0.25), float32(3.14), float32(42.0), "bin\x00cat\x00a", "bin\x00cat\x00b")

	g := loadGolden(f)
	m, err := catboost.LoadFromFile(filepath.Join("testdata", g.CatClf.File))
	if err != nil {
		f.Fatalf("LoadFromFile: %v", err)
	}
	f.Cleanup(func() { _ = m.Close() })

	f.Fuzz(func(t *testing.T, f0, f1, f2 float32, c0, c1 string) {
		floats2D := [][]float32{{f0, f1, f2}}
		cats2D := [][]string{{c0, c1}}

		want, err := m.Predict(floats2D, cats2D)
		if err != nil {
			t.Fatalf("Predict: %v", err)
		}

		dst := make([]float64, 1)
		hashes := []int32{catboost.HashCatFeature(c0), catboost.HashCatFeature(c1)}
		if err := m.PredictFlat(1, []float32{f0, f1, f2}, hashes, dst); err != nil {
			t.Fatalf("PredictFlat: %v", err)
		}

		if !slices.EqualFunc(want, dst, func(a, b float64) bool {
			return math.Float64bits(a) == math.Float64bits(b)
		}) {
			t.Fatalf("mismatch: Predict=%v PredictFlat=%v", want, dst)
		}
	})
}
