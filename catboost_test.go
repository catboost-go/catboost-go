package catboost_test

import (
	"encoding/json"
	"errors"
	"math"
	"os"
	"path/filepath"
	"slices"
	"sync"
	"testing"

	catboost "github.com/catboost-go/catboost-go"
)

type goldenSuite struct {
	FloatReg struct {
		File      string      `json:"file"`
		Floats    [][]float32 `json:"floats"`
		Raw       []float64   `json:"raw"`
		Exponent  []float64   `json:"exponent"`
		Staged2_9 []float64   `json:"staged_2_9"`
	} `json:"float_reg"`

	CatClf struct {
		File       string      `json:"file"`
		Floats     [][]float32 `json:"floats"`
		Cats       [][]string  `json:"cats"`
		Raw        []float64   `json:"raw"`
		ProbClass1 []float64   `json:"prob_class1"`
		Class      []float64   `json:"class"`
		Staged1_7  []float64   `json:"staged_1_7"`
	} `json:"cat_clf"`

	CatOnly struct {
		File     string     `json:"file"`
		Cats     [][]string `json:"cats"`
		IntsCol0 []int64    `json:"ints_col0"`
		Raw      []float64  `json:"raw"`
	} `json:"cat_only"`

	Multiclass struct {
		File      string      `json:"file"`
		Floats    [][]float32 `json:"floats"`
		Cats      [][]string  `json:"cats"`
		Raw       []float64   `json:"raw"`
		Prob      []float64   `json:"prob"`
		MultiProb []float64   `json:"multi_prob"`
		Class     []float64   `json:"class"`
	} `json:"multiclass"`

	UncertaintyReg struct {
		File                string      `json:"file"`
		Floats              [][]float32 `json:"floats"`
		RMSEWithUncertainty []float64   `json:"rmse_with_uncertainty"`
	} `json:"uncertainty_reg"`

	TextClf struct {
		File      string      `json:"file"`
		Floats    [][]float32 `json:"floats"`
		Cats      [][]string  `json:"cats"`
		Texts     [][]string  `json:"texts"`
		Raw       []float64   `json:"raw"`
		Staged0_5 []float64   `json:"staged_0_5"`
	} `json:"text_clf"`

	EmbReg struct {
		File       string        `json:"file"`
		Floats     [][]float32   `json:"floats"`
		Embeddings [][][]float32 `json:"embeddings"`
		Raw        []float64     `json:"raw"`
		Staged0_6  []float64     `json:"staged_0_6"`
	} `json:"emb_reg"`
}

func loadGolden(tb testing.TB) goldenSuite {
	tb.Helper()
	b, err := os.ReadFile(filepath.Join("testdata", "golden.json"))
	if err != nil {
		tb.Fatalf("read golden.json: %v", err)
	}
	var g goldenSuite
	if err := json.Unmarshal(b, &g); err != nil {
		tb.Fatalf("unmarshal golden.json: %v", err)
	}
	return g
}

func assertCloseSlice(t *testing.T, label string, got, want []float64, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: length mismatch: got %d (%v), want %d (%v)", label, len(got), got, len(want), want)
	}
	for i := range want {
		diff := math.Abs(got[i] - want[i])
		if math.IsNaN(got[i]) || diff > tol {
			t.Fatalf("%s[%d]: got %.15g, want %.15g (diff %.3e > %.3e)", label, i, got[i], want[i], diff, tol)
		}
	}
}

func flattenFloats(rows [][]float32) []float32 {
	if len(rows) == 0 {
		return nil
	}
	cols := len(rows[0])
	out := make([]float32, 0, len(rows)*cols)
	for _, r := range rows {
		out = append(out, r...)
	}
	return out
}

func flattenCatHashes(rows [][]string) []int32 {
	if len(rows) == 0 {
		return nil
	}
	cols := len(rows[0])
	out := make([]int32, 0, len(rows)*cols)
	for _, r := range rows {
		for _, s := range r {
			out = append(out, catboost.HashCatFeature(s))
		}
	}
	return out
}

func TestLoaderAndErrorCapture(t *testing.T) {
	if err := catboost.Init(""); err != nil {
		t.Fatalf("Init(\"\"): %v", err)
	}
	if catboost.LoadedLibraryPath() == "" {
		t.Fatal("LoadedLibraryPath() is empty after Init")
	}
	if v := catboost.ApplierHeaderVersion(); v == "" || v[0] != 'v' {
		t.Fatalf("unexpected ApplierHeaderVersion: %q", v)
	}
	if err := catboost.Init(""); err != nil {
		t.Fatalf("idempotent Init(\"\") failed: %v", err)
	}
	if err := catboost.Init("/nonexistent/other/libcatboostmodel.so"); !errors.Is(err, catboost.ErrAlreadyInitialized) {
		t.Fatalf("Init with conflicting path: got %v, want ErrAlreadyInitialized", err)
	}

	if _, err := catboost.LoadFromBuffer(nil); !errors.Is(err, catboost.ErrEmptyModelBuffer) {
		t.Fatalf("LoadFromBuffer(nil): got %v, want ErrEmptyModelBuffer", err)
	}

	// Corrupt .cbm buffer must surface the real C++ exception message (not "<nil>").
	_, err := catboost.LoadFromBuffer([]byte("corrupt-catboost-model-bytes"))
	if !errors.Is(err, catboost.ErrLoadModel) {
		t.Fatalf("LoadFromBuffer(corrupt): got %v, want ErrLoadModel", err)
	}
	if len(err.Error()) <= len(catboost.ErrLoadModel.Error())+3 {
		t.Fatalf("expected C++ exception details in error, got %q", err.Error())
	}

	_, err = catboost.LoadFromFile(filepath.Join("testdata", "does_not_exist.cbm"))
	if !errors.Is(err, catboost.ErrLoadModel) {
		t.Fatalf("LoadFromFile(missing): got %v, want ErrLoadModel", err)
	}
}

func TestFloatRegressorParityAndZeroAlloc(t *testing.T) {
	g := loadGolden(t)
	modelPath := filepath.Join("testdata", g.FloatReg.File)

	rawBytes, err := os.ReadFile(modelPath)
	if err != nil {
		t.Fatalf("read %s: %v", modelPath, err)
	}
	m, err := catboost.LoadFromBuffer(rawBytes)
	if err != nil {
		t.Fatalf("LoadFromBuffer: %v", err)
	}
	defer m.Close()

	if m.FloatFeaturesCount() != 4 || m.CatFeaturesCount() != 0 || m.TextFeaturesCount() != 0 || m.EmbeddingFeaturesCount() != 0 {
		t.Fatalf("unexpected feature counts: float=%d cat=%d text=%d emb=%d",
			m.FloatFeaturesCount(), m.CatFeaturesCount(), m.TextFeaturesCount(), m.EmbeddingFeaturesCount())
	}
	if m.FeaturesCount() != 4 || m.TreeCount() != 12 || m.DimensionsCount() != 1 || m.PredictionDimensionsCount() != 1 {
		t.Fatalf("unexpected model counts: features=%d trees=%d dims=%d predDims=%d",
			m.FeaturesCount(), m.TreeCount(), m.DimensionsCount(), m.PredictionDimensionsCount())
	}

	fIdx, err := m.FloatFeatureIndices()
	if err != nil || !slices.Equal(fIdx, []int{0, 1, 2, 3}) {
		t.Fatalf("FloatFeatureIndices: got %v, err=%v", fIdx, err)
	}
	cIdx, err := m.CatFeatureIndices()
	if err != nil || len(cIdx) != 0 {
		t.Fatalf("CatFeatureIndices: got %v, err=%v", cIdx, err)
	}
	names, err := m.UsedFeatureNames()
	if err != nil || !slices.Equal(names, []string{"f0", "f1", "f2", "f3"}) {
		t.Fatalf("UsedFeatureNames: got %v, err=%v", names, err)
	}
	if !m.HasMetadataKey(catboost.MetaModelGUID) || m.InfoValue(catboost.MetaModelGUID) == "" {
		t.Fatal("expected non-empty model_guid metadata")
	}
	if _, ok := m.LookupInfoValue("nonexistent_metadata_key_123"); ok {
		t.Fatal("expected false for missing metadata key")
	}
	devs, err := m.SupportedEvaluatorTypes()
	if err != nil || !slices.Contains(devs, catboost.EvaluatorCPU) {
		t.Fatalf("SupportedEvaluatorTypes: got %v, err=%v", devs, err)
	}

	// 1. RawFormulaVal: Predict vs PredictSingle vs PredictFlat vs Python golden.
	preds, err := m.Predict(g.FloatReg.Floats, nil)
	if err != nil {
		t.Fatalf("Predict: %v", err)
	}
	assertCloseSlice(t, "float_reg.Predict(Raw)", preds, g.FloatReg.Raw, 1e-12)

	// Empty-row categorical slice compatibility (for callers passing make([][]string, N)).
	emptyCatRows := make([][]string, len(g.FloatReg.Floats))
	predsCompat, err := m.Predict(g.FloatReg.Floats, emptyCatRows)
	if err != nil {
		t.Fatalf("Predict(emptyCatRows): %v", err)
	}
	assertCloseSlice(t, "float_reg.Predict(emptyCatRows)", predsCompat, preds, 0)

	single, err := m.PredictSingle(g.FloatReg.Floats[1], nil)
	if err != nil {
		t.Fatalf("PredictSingle: %v", err)
	}
	assertCloseSlice(t, "float_reg.PredictSingle", single, g.FloatReg.Raw[1:2], 1e-12)

	nDocs := len(g.FloatReg.Floats)
	flatFloats := flattenFloats(g.FloatReg.Floats)
	dst := make([]float64, nDocs)
	if err := m.PredictFlat(nDocs, flatFloats, nil, dst); err != nil {
		t.Fatalf("PredictFlat: %v", err)
	}
	assertCloseSlice(t, "float_reg.PredictFlat vs Predict", dst, preds, 0)

	// 2. Staged evaluation [2, 9).
	staged, err := m.PredictStaged(g.FloatReg.Floats, nil, 2, 9)
	if err != nil {
		t.Fatalf("PredictStaged: %v", err)
	}
	assertCloseSlice(t, "float_reg.PredictStaged[2,9)", staged, g.FloatReg.Staged2_9, 1e-12)

	stagedFlat := make([]float64, nDocs)
	if err := m.PredictFlatStaged(nDocs, flatFloats, 2, 9, stagedFlat); err != nil {
		t.Fatalf("PredictFlatStaged: %v", err)
	}
	assertCloseSlice(t, "float_reg.PredictFlatStaged vs PredictStaged", stagedFlat, staged, 0)

	// 3. Zero-allocation verification on hot path.
	allocs := testing.AllocsPerRun(100, func() {
		if err := m.PredictFlat(nDocs, flatFloats, nil, dst); err != nil {
			t.Fatal(err)
		}
	})
	if !raceEnabled && allocs != 0 {
		t.Fatalf("PredictFlat allocated %.2f allocs/op, want 0", allocs)
	}

	stagedAllocs := testing.AllocsPerRun(100, func() {
		if err := m.PredictFlatStaged(nDocs, flatFloats, 2, 9, stagedFlat); err != nil {
			t.Fatal(err)
		}
	})
	if !raceEnabled && stagedAllocs != 0 {
		t.Fatalf("PredictFlatStaged allocated %.2f allocs/op, want 0", stagedAllocs)
	}

	// 4. Exponent prediction type.
	if err := m.SetPredictionType(catboost.Exponent); err != nil {
		t.Fatalf("SetPredictionType(Exponent): %v", err)
	}
	if m.PredictionType() != catboost.Exponent {
		t.Fatalf("PredictionType(): got %v, want Exponent", m.PredictionType())
	}
	expPreds, err := m.Predict(g.FloatReg.Floats, nil)
	if err != nil {
		t.Fatalf("Predict(Exponent): %v", err)
	}
	assertCloseSlice(t, "float_reg.Exponent", expPreds, g.FloatReg.Exponent, 1e-12)
}

func TestCatClassifierIgnoredColumnsAndHashedParity(t *testing.T) {
	g := loadGolden(t)
	m, err := catboost.LoadFromFile(filepath.Join("testdata", g.CatClf.File))
	if err != nil {
		t.Fatalf("LoadFromFile: %v", err)
	}
	defer m.Close()

	// Dataset had 5 columns [num_a(0), region(1), unused_col(2), num_b(3), tier(4)].
	// Even with ignored_features=[2], CatBoost keeps all 3 float column slots [0, 2, 3] in schema.
	fIdx, err := m.FloatFeatureIndices()
	if err != nil || !slices.Equal(fIdx, []int{0, 2, 3}) {
		t.Fatalf("FloatFeatureIndices: got %v, want [0 2 3], err=%v", fIdx, err)
	}
	cIdx, err := m.CatFeatureIndices()
	if err != nil || !slices.Equal(cIdx, []int{1, 4}) {
		t.Fatalf("CatFeatureIndices: got %v, want [1 4], err=%v", cIdx, err)
	}

	nDocs := len(g.CatClf.Floats)
	flatFloats := flattenFloats(g.CatClf.Floats)
	flatHashes := flattenCatHashes(g.CatClf.Cats)

	// Verify batch HashCatFeatures matches single HashCatFeature with 0 allocs when dst is preallocated.
	flatStrings := make([]string, 0, len(flatHashes))
	for _, r := range g.CatClf.Cats {
		flatStrings = append(flatStrings, r...)
	}
	batchHashes := catboost.HashCatFeatures(flatStrings, make([]int32, len(flatStrings)))
	if !slices.Equal(batchHashes, flatHashes) {
		t.Fatalf("HashCatFeatures mismatch: got %v, want %v", batchHashes, flatHashes)
	}
	hashAllocs := testing.AllocsPerRun(100, func() {
		_ = catboost.HashCatFeature("express_category_value")
		_ = catboost.HashCatFeatures(flatStrings, batchHashes)
	})
	if !raceEnabled && hashAllocs != 0 {
		t.Fatalf("HashCatFeature / HashCatFeatures allocated %.2f allocs/op, want 0", hashAllocs)
	}

	// RawFormulaVal: string Predict vs hashed PredictFlat vs Python golden.
	preds, err := m.Predict(g.CatClf.Floats, g.CatClf.Cats)
	if err != nil {
		t.Fatalf("Predict(Raw): %v", err)
	}
	assertCloseSlice(t, "cat_clf.Predict(Raw)", preds, g.CatClf.Raw, 1e-12)

	dst := make([]float64, nDocs)
	if err := m.PredictFlat(nDocs, flatFloats, flatHashes, dst); err != nil {
		t.Fatalf("PredictFlat(Raw): %v", err)
	}
	assertCloseSlice(t, "cat_clf.PredictFlat vs Predict (exact bit-for-bit)", dst, preds, 0)

	flatAllocs := testing.AllocsPerRun(100, func() {
		if err := m.PredictFlat(nDocs, flatFloats, flatHashes, dst); err != nil {
			t.Fatal(err)
		}
	})
	if !raceEnabled && flatAllocs != 0 {
		t.Fatalf("PredictFlat(with cats) allocated %.2f allocs/op, want 0", flatAllocs)
	}

	// Staged [1, 7) with categorical strings.
	staged, err := m.PredictStaged(g.CatClf.Floats, g.CatClf.Cats, 1, 7)
	if err != nil {
		t.Fatalf("PredictStaged: %v", err)
	}
	assertCloseSlice(t, "cat_clf.PredictStaged[1,7)", staged, g.CatClf.Staged1_7, 1e-12)

	// Probability.
	if err := m.SetPredictionType(catboost.Probability); err != nil {
		t.Fatalf("SetPredictionType(Probability): %v", err)
	}
	probs, err := m.Predict(g.CatClf.Floats, g.CatClf.Cats)
	if err != nil {
		t.Fatalf("Predict(Probability): %v", err)
	}
	assertCloseSlice(t, "cat_clf.Probability", probs, g.CatClf.ProbClass1, 1e-12)

	// Class.
	if err := m.SetPredictionTypeString("Class"); err != nil {
		t.Fatalf("SetPredictionTypeString(Class): %v", err)
	}
	classes, err := m.Predict(g.CatClf.Floats, g.CatClf.Cats)
	if err != nil {
		t.Fatalf("Predict(Class): %v", err)
	}
	assertCloseSlice(t, "cat_clf.Class", classes, g.CatClf.Class, 1e-12)
}

func TestCatOnlyModelAndIntegerCatHash(t *testing.T) {
	g := loadGolden(t)
	m, err := catboost.LoadFromFile(filepath.Join("testdata", g.CatOnly.File))
	if err != nil {
		t.Fatalf("LoadFromFile: %v", err)
	}
	defer m.Close()

	if m.FloatFeaturesCount() != 0 || m.CatFeaturesCount() != 2 {
		t.Fatalf("expected float=0 cat=2, got float=%d cat=%d", m.FloatFeaturesCount(), m.CatFeaturesCount())
	}

	preds, err := m.Predict(nil, g.CatOnly.Cats)
	if err != nil {
		t.Fatalf("Predict(nil, cats): %v", err)
	}
	assertCloseSlice(t, "cat_only.Predict", preds, g.CatOnly.Raw, 1e-12)

	// Build hashes using HashIntCatFeature for column 0 and HashCatFeature for column 1.
	nDocs := len(g.CatOnly.Cats)
	hashes := make([]int32, 0, nDocs*2)
	for i, row := range g.CatOnly.Cats {
		intHash := catboost.HashIntCatFeature(g.CatOnly.IntsCol0[i])
		strHash := catboost.HashCatFeature(row[0])
		if intHash != strHash {
			t.Fatalf("HashIntCatFeature(%d)=%d != HashCatFeature(%q)=%d",
				g.CatOnly.IntsCol0[i], intHash, row[0], strHash)
		}
		hashes = append(hashes, intHash, catboost.HashCatFeature(row[1]))
	}

	dst := make([]float64, nDocs)
	if err := m.PredictFlat(nDocs, nil, hashes, dst); err != nil {
		t.Fatalf("PredictFlat(nil floats): %v", err)
	}
	assertCloseSlice(t, "cat_only.PredictFlat", dst, preds, 0)
}

func TestMulticlassAndUncertaintyAndTextAndEmbeddings(t *testing.T) {
	g := loadGolden(t)

	// 1. Multiclass (3 classes).
	mc, err := catboost.LoadFromFile(filepath.Join("testdata", g.Multiclass.File))
	if err != nil {
		t.Fatalf("LoadFromFile(multiclass): %v", err)
	}
	defer mc.Close()

	if mc.DimensionsCount() != 3 || mc.PredictionDimensionsCount() != 3 {
		t.Fatalf("multiclass dims: got dims=%d predDims=%d", mc.DimensionsCount(), mc.PredictionDimensionsCount())
	}
	mcRaw, err := mc.Predict(g.Multiclass.Floats, g.Multiclass.Cats)
	if err != nil {
		t.Fatalf("mc.Predict(Raw): %v", err)
	}
	assertCloseSlice(t, "multiclass.Raw", mcRaw, g.Multiclass.Raw, 1e-12)

	rows2D, err := mc.ReshapePredictions(mcRaw)
	if err != nil || len(rows2D) != len(g.Multiclass.Floats) || len(rows2D[0]) != 3 {
		t.Fatalf("ReshapePredictions: rows=%d err=%v", len(rows2D), err)
	}

	if err := mc.SetPredictionType(catboost.Probability); err != nil {
		t.Fatalf("SetPredictionType(Probability): %v", err)
	}
	mcSoftmax, err := mc.Predict(g.Multiclass.Floats, g.Multiclass.Cats)
	if err != nil {
		t.Fatalf("mc.Predict(Probability): %v", err)
	}
	assertCloseSlice(t, "multiclass.Probability(Softmax)", mcSoftmax, g.Multiclass.Prob, 1e-12)

	if err := mc.SetPredictionType(catboost.MultiProbability); err != nil {
		t.Fatalf("SetPredictionType(MultiProbability): %v", err)
	}
	mcProb, err := mc.Predict(g.Multiclass.Floats, g.Multiclass.Cats)
	if err != nil {
		t.Fatalf("mc.Predict(MultiProbability): %v", err)
	}
	assertCloseSlice(t, "multiclass.MultiProbability", mcProb, g.Multiclass.MultiProb, 1e-12)

	if err := mc.SetPredictionType(catboost.Class); err != nil {
		t.Fatalf("SetPredictionType(Class): %v", err)
	}
	if mc.PredictionDimensionsCount() != 1 {
		t.Fatalf("expected PredictionDimensionsCount()==1 for Class, got %d", mc.PredictionDimensionsCount())
	}
	mcClass, err := mc.Predict(g.Multiclass.Floats, g.Multiclass.Cats)
	if err != nil {
		t.Fatalf("mc.Predict(Class): %v", err)
	}
	assertCloseSlice(t, "multiclass.Class", mcClass, g.Multiclass.Class, 1e-12)

	// 2. RMSEWithUncertainty (2 output dimensions per document).
	unc, err := catboost.LoadFromFile(filepath.Join("testdata", g.UncertaintyReg.File))
	if err != nil {
		t.Fatalf("LoadFromFile(uncertainty): %v", err)
	}
	defer unc.Close()

	if err := unc.SetPredictionType(catboost.RMSEWithUncertainty); err != nil {
		t.Fatalf("SetPredictionType(RMSEWithUncertainty): %v", err)
	}
	if unc.PredictionDimensionsCount() != 2 {
		t.Fatalf("expected PredictionDimensionsCount()==2, got %d", unc.PredictionDimensionsCount())
	}
	uncPreds, err := unc.Predict(g.UncertaintyReg.Floats, nil)
	if err != nil {
		t.Fatalf("unc.Predict: %v", err)
	}
	assertCloseSlice(t, "uncertainty.RMSEWithUncertainty", uncPreds, g.UncertaintyReg.RMSEWithUncertainty, 1e-12)

	// 3. Text features.
	tm, err := catboost.LoadFromFile(filepath.Join("testdata", g.TextClf.File))
	if err != nil {
		t.Fatalf("LoadFromFile(text): %v", err)
	}
	defer tm.Close()

	if tm.TextFeaturesCount() != 1 {
		t.Fatalf("expected TextFeaturesCount()==1, got %d", tm.TextFeaturesCount())
	}
	tIdx, err := tm.TextFeatureIndices()
	if err != nil || !slices.Equal(tIdx, []int{2}) {
		t.Fatalf("TextFeatureIndices: got %v, err=%v", tIdx, err)
	}
	tPreds, err := tm.PredictText(g.TextClf.Floats, g.TextClf.Cats, g.TextClf.Texts)
	if err != nil {
		t.Fatalf("PredictText: %v", err)
	}
	assertCloseSlice(t, "text_clf.PredictText", tPreds, g.TextClf.Raw, 1e-12)

	tSingle, err := tm.PredictSingleText(g.TextClf.Floats[0], g.TextClf.Cats[0], g.TextClf.Texts[0])
	if err != nil {
		t.Fatalf("PredictSingleText: %v", err)
	}
	assertCloseSlice(t, "text_clf.PredictSingleText", tSingle, g.TextClf.Raw[:1], 1e-12)

	tStaged, err := tm.PredictTextStaged(g.TextClf.Floats, g.TextClf.Cats, g.TextClf.Texts, 0, 5)
	if err != nil {
		t.Fatalf("PredictTextStaged: %v", err)
	}
	assertCloseSlice(t, "text_clf.PredictTextStaged", tStaged, g.TextClf.Staged0_5, 1e-12)

	// 4. Embedding features.
	em, err := catboost.LoadFromFile(filepath.Join("testdata", g.EmbReg.File))
	if err != nil {
		t.Fatalf("LoadFromFile(emb): %v", err)
	}
	defer em.Close()

	if em.EmbeddingFeaturesCount() != 1 {
		t.Fatalf("expected EmbeddingFeaturesCount()==1, got %d", em.EmbeddingFeaturesCount())
	}
	eIdx, err := em.EmbeddingFeatureIndices()
	if err != nil || !slices.Equal(eIdx, []int{1}) {
		t.Fatalf("EmbeddingFeatureIndices: got %v, err=%v", eIdx, err)
	}
	ePreds, err := em.PredictEmbeddings(g.EmbReg.Floats, nil, nil, g.EmbReg.Embeddings)
	if err != nil {
		t.Fatalf("PredictEmbeddings: %v", err)
	}
	assertCloseSlice(t, "emb_reg.PredictEmbeddings", ePreds, g.EmbReg.Raw, 1e-12)

	eStaged, err := em.PredictEmbeddingsStaged(g.EmbReg.Floats, nil, nil, g.EmbReg.Embeddings, 0, 6)
	if err != nil {
		t.Fatalf("PredictEmbeddingsStaged: %v", err)
	}
	assertCloseSlice(t, "emb_reg.PredictEmbeddingsStaged", eStaged, g.EmbReg.Staged0_6, 1e-12)
}

func TestLargeBatchValidationAndConcurrentStress(t *testing.T) {
	g := loadGolden(t)
	m, err := catboost.LoadFromFile(filepath.Join("testdata", g.CatClf.File))
	if err != nil {
		t.Fatalf("LoadFromFile: %v", err)
	}

	// Large batch > 256 docs exercises heap scratch allocation path in bridge.c.
	const bigN = 1024
	bigFloats := make([][]float32, bigN)
	bigCats := make([][]string, bigN)
	for i := range bigN {
		srcIdx := i % len(g.CatClf.Floats)
		bigFloats[i] = g.CatClf.Floats[srcIdx]
		bigCats[i] = g.CatClf.Cats[srcIdx]
	}
	flatFloats := flattenFloats(bigFloats)
	flatHashes := flattenCatHashes(bigCats)

	bigPreds, err := m.Predict(bigFloats, bigCats)
	if err != nil {
		t.Fatalf("Predict(1024): %v", err)
	}
	bigDst := make([]float64, bigN)
	if err := m.PredictFlat(bigN, flatFloats, flatHashes, bigDst); err != nil {
		t.Fatalf("PredictFlat(1024): %v", err)
	}
	assertCloseSlice(t, "large_batch_1024", bigDst, bigPreds, 0)

	// Input validation edge cases.
	if empty, err := m.Predict(nil, nil); err != nil || len(empty) != 0 {
		t.Fatalf("Predict(nil,nil): got %v, err=%v", empty, err)
	}
	if err := m.PredictFlat(0, nil, nil, nil); err != nil {
		t.Fatalf("PredictFlat(0): %v", err)
	}
	if err := m.PredictFlat(-1, nil, nil, nil); !errors.Is(err, catboost.ErrInvalidBatch) {
		t.Fatalf("PredictFlat(-1): got %v, want ErrInvalidBatch", err)
	}
	if err := m.PredictFlat(1<<62, nil, nil, nil); !errors.Is(err, catboost.ErrInvalidBatch) {
		t.Fatalf("PredictFlat(overflow): got %v, want ErrInvalidBatch", err)
	}
	if err := m.PredictFlat(2, flatFloats[:3], flatHashes[:4], bigDst); !errors.Is(err, catboost.ErrInvalidBatch) {
		t.Fatalf("PredictFlat(bad floats): got %v, want ErrInvalidBatch", err)
	}
	if err := m.PredictFlat(2, flatFloats[:6], flatHashes[:4], bigDst[:1]); !errors.Is(err, catboost.ErrOutputBufferTooSmall) {
		t.Fatalf("PredictFlat(small dst): got %v, want ErrOutputBufferTooSmall", err)
	}
	if _, err := m.PredictStaged(g.CatClf.Floats, g.CatClf.Cats, 5, 3); !errors.Is(err, catboost.ErrInvalidBatch) {
		t.Fatalf("PredictStaged(invalid range): got %v, want ErrInvalidBatch", err)
	}

	// Concurrent stress test across 50 goroutines (designed for -race and GODEBUG=cgocheck=2).
	const goroutines = 50
	const iters = 40
	var wg sync.WaitGroup
	wg.Add(goroutines)
	for gID := range goroutines {
		go func(id int) {
			defer wg.Done()
			localDst := make([]float64, len(g.CatClf.Floats))
			smallFloats := flattenFloats(g.CatClf.Floats)
			smallHashes := flattenCatHashes(g.CatClf.Cats)

			for it := range iters {
				if it%2 == 0 {
					if err := m.PredictFlat(len(g.CatClf.Floats), smallFloats, smallHashes, localDst); err != nil {
						t.Errorf("g=%d PredictFlat: %v", id, err)
						return
					}
					for k, want := range g.CatClf.Raw {
						if math.Abs(localDst[k]-want) > 1e-12 {
							t.Errorf("g=%d score mismatch at %d: got %v want %v", id, k, localDst[k], want)
							return
						}
					}
				} else {
					out, err := m.Predict(g.CatClf.Floats, g.CatClf.Cats)
					if err != nil {
						t.Errorf("g=%d Predict: %v", id, err)
						return
					}
					if len(out) != len(g.CatClf.Raw) {
						t.Errorf("g=%d len=%d", id, len(out))
						return
					}
				}
				if it == 0 {
					if _, err := m.UsedFeatureNames(); err != nil {
						t.Errorf("g=%d UsedFeatureNames: %v", id, err)
						return
					}
					_ = m.InfoValue(catboost.MetaModelGUID)
				}
			}
		}(gID)
	}
	wg.Wait()

	// Idempotent Close and ErrModelClosed checks.
	if err := m.Close(); err != nil {
		t.Fatalf("first Close: %v", err)
	}
	if err := m.Close(); err != nil {
		t.Fatalf("second Close: %v", err)
	}
	if _, err := m.Predict(g.CatClf.Floats, g.CatClf.Cats); !errors.Is(err, catboost.ErrModelClosed) {
		t.Fatalf("Predict after Close: got %v, want ErrModelClosed", err)
	}
	if err := m.PredictFlat(1, []float32{1, 2, 3}, []int32{1, 2}, make([]float64, 1)); !errors.Is(err, catboost.ErrModelClosed) {
		t.Fatalf("PredictFlat after Close: got %v, want ErrModelClosed", err)
	}
	if _, err := m.UsedFeatureNames(); !errors.Is(err, catboost.ErrModelClosed) {
		t.Fatalf("UsedFeatureNames after Close: got %v, want ErrModelClosed", err)
	}
}
