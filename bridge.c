#include "bridge.h"

#include <dlfcn.h>
#include <limits.h>
#include <stdalign.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(sizeof(int) == sizeof(int32_t), "catboost C API expects 32-bit int");
_Static_assert(sizeof(void *) == sizeof(void (*)(void)), "POSIX dlsym requires function pointer size == void*");
_Static_assert(sizeof(const float *) == sizeof(void *), "pointer sizes must match");
_Static_assert(sizeof(const int *) == sizeof(void *), "pointer sizes must match");
_Static_assert(sizeof(const char *) == sizeof(void *), "pointer sizes must match");
_Static_assert(sizeof(const char **) == sizeof(void *), "pointer sizes must match");
_Static_assert(_Alignof(void *) >= _Alignof(int), "pointer alignment must cover int alignment");

#define CB_STACK_DOCS 256
#define CB_COL_CACHE_SLOTS 8

static bool cb_mul_size(size_t a, size_t b, size_t *out) {
    if (a != 0 && b > SIZE_MAX / a) {
        return false;
    }
    *out = a * b;
    return true;
}

static bool cb_add_size(size_t a, size_t b, size_t *out) {
    if (b > SIZE_MAX - a) {
        return false;
    }
    *out = a + b;
    return true;
}

typedef struct {
    void *dl_handle;

    // Lifecycle & errors
    ModelCalcerHandle *(*ModelCalcerCreate)(void);
    void (*ModelCalcerDelete)(ModelCalcerHandle *);
    const char *(*GetErrorString)(void);
    bool (*LoadFullModelFromFile)(ModelCalcerHandle *, const char *);
    bool (*LoadFullModelFromBuffer)(ModelCalcerHandle *, const void *, size_t);
    bool (*LoadFullModelZeroCopy)(ModelCalcerHandle *, const void *, size_t); // optional (CatBoost >= 1.2.9)

    // Evaluator & prediction config
    bool (*EnableGPUEvaluation)(ModelCalcerHandle *, int);
    bool (*GetSupportedEvaluatorTypes)(ModelCalcerHandle *, enum ECatBoostApiFormulaEvaluatorType **, size_t *);
    bool (*SetPredictionType)(ModelCalcerHandle *, enum EApiPredictionType);
    bool (*SetPredictionTypeString)(ModelCalcerHandle *, const char *);

    // Feature counts, indices & metadata
    size_t (*GetFloatFeaturesCount)(ModelCalcerHandle *);
    size_t (*GetCatFeaturesCount)(ModelCalcerHandle *);
    size_t (*GetTextFeaturesCount)(ModelCalcerHandle *);
    size_t (*GetEmbeddingFeaturesCount)(ModelCalcerHandle *); // optional on older builds
    size_t (*GetTreeCount)(ModelCalcerHandle *);
    size_t (*GetDimensionsCount)(ModelCalcerHandle *);
    size_t (*GetPredictionDimensionsCount)(ModelCalcerHandle *); // optional on older builds

    bool (*GetFloatFeatureIndices)(ModelCalcerHandle *, size_t **, size_t *);
    bool (*GetCatFeatureIndices)(ModelCalcerHandle *, size_t **, size_t *);
    bool (*GetTextFeatureIndices)(ModelCalcerHandle *, size_t **, size_t *);
    bool (*GetEmbeddingFeatureIndices)(ModelCalcerHandle *, size_t **, size_t *); // optional

    bool (*CheckModelMetadataHasKey)(ModelCalcerHandle *, const char *, size_t);
    size_t (*GetModelInfoValueSize)(ModelCalcerHandle *, const char *, size_t);
    const char *(*GetModelInfoValue)(ModelCalcerHandle *, const char *, size_t);
    bool (*GetModelUsedFeaturesNames)(ModelCalcerHandle *, char ***, size_t *);

    // Hashing & inference symbols
    int (*GetStringCatFeatureHash)(const char *, size_t);
    int (*GetIntegerCatFeatureHash)(long long);

    bool (*CalcModelPredictionFlat)(ModelCalcerHandle *, size_t, const float **, size_t, double *, size_t);
    bool (*CalcModelPredictionFlatStaged)(ModelCalcerHandle *, size_t, size_t, size_t, const float **, size_t, double *, size_t);
    bool (*CalcModelPrediction)(ModelCalcerHandle *, size_t, const float **, size_t, const char ***, size_t, double *, size_t);
    bool (*CalcModelPredictionStaged)(ModelCalcerHandle *, size_t, size_t, size_t, const float **, size_t, const char ***, size_t, double *, size_t);
    bool (*CalcModelPredictionSingle)(ModelCalcerHandle *, const float *, size_t, const char **, size_t, double *, size_t);
    bool (*CalcModelPredictionSingleStaged)(ModelCalcerHandle *, size_t, size_t, const float *, size_t, const char **, size_t, double *, size_t);
    bool (*CalcModelPredictionText)(ModelCalcerHandle *, size_t, const float **, size_t, const char ***, size_t, const char ***, size_t, double *, size_t);
    bool (*CalcModelPredictionTextStaged)(ModelCalcerHandle *, size_t, size_t, size_t, const float **, size_t, const char ***, size_t, const char ***, size_t, double *, size_t);
    bool (*CalcModelPredictionWithHashedCatFeatures)(ModelCalcerHandle *, size_t, const float **, size_t, const int **, size_t, double *, size_t);

    // Optional newer or specialized inference entry points
    bool (*CalcModelPredictionFlatTransposed)(ModelCalcerHandle *, size_t, const float **, size_t, double *, size_t);
    bool (*CalcModelPredictionFlatTransposedStaged)(ModelCalcerHandle *, size_t, size_t, size_t, const float **, size_t, double *, size_t);
    bool (*PredictSpecificClassWithHashedCatFeatures)(ModelCalcerHandle *, size_t, const float **, size_t, const int **, size_t, int, double *, size_t);
    bool (*CalcModelPredictionTextAndEmbeddings)(ModelCalcerHandle *, size_t, const float **, size_t, const char ***, size_t, const char ***, size_t, const float ***, size_t *, size_t, double *, size_t);
    bool (*CalcModelPredictionTextAndEmbeddingsStaged)(ModelCalcerHandle *, size_t, size_t, size_t, const float **, size_t, const char ***, size_t, const char ***, size_t, const float ***, size_t *, size_t, double *, size_t);
    bool (*CalcModelPredictionWithHashedCatFeaturesAndTextFeatures)(ModelCalcerHandle *, size_t, const float **, size_t, const int **, size_t, const char ***, size_t, double *, size_t);
    bool (*CalcModelPredictionWithHashedCatFeaturesAndTextAndEmbeddingFeatures)(ModelCalcerHandle *, size_t, const float **, size_t, const int **, size_t, const char ***, size_t, const float ***, size_t *, size_t, double *, size_t);
} cb_api_table;

static cb_api_table api;

static void cb_write_err(char *err_buf, size_t err_buf_len, const char *msg) {
    if (err_buf == NULL || err_buf_len == 0) {
        return;
    }
    if (msg == NULL || msg[0] == '\0') {
        msg = "unknown catboost error";
    }
    snprintf(err_buf, err_buf_len, "%s", msg);
}

static void cb_copy_last_error(char *err_buf, size_t err_buf_len) {
    if (err_buf == NULL || err_buf_len == 0) {
        return;
    }
    const char *msg = NULL;
    if (api.GetErrorString != NULL) {
        msg = api.GetErrorString();
    }
    cb_write_err(err_buf, err_buf_len, msg);
}

static bool cb_bind_required(void *handle, void *dst_fn_ptr, size_t fn_ptr_size, const char *sym, char *err_buf, size_t err_buf_len) {
    dlerror();
    void *fn = dlsym(handle, sym);
    const char *err = dlerror();
    if (fn == NULL) {
        if (err_buf != NULL && err_buf_len > 0) {
            if (err != NULL) {
                snprintf(err_buf, err_buf_len, "missing symbol %s: %s", sym, err);
            } else {
                snprintf(err_buf, err_buf_len, "missing symbol %s", sym);
            }
        }
        return false;
    }
    memcpy(dst_fn_ptr, &fn, fn_ptr_size);
    return true;
}

static void cb_bind_optional(void *handle, void *dst_fn_ptr, size_t fn_ptr_size, const char *sym) {
    dlerror();
    void *fn = dlsym(handle, sym);
    dlerror();
    memcpy(dst_fn_ptr, &fn, fn_ptr_size);
}

bool cb_load_library(const char *path, char *err_buf, size_t err_buf_len) {
    dlerror();
    void *h = dlopen(path, RTLD_LAZY | RTLD_LOCAL);
    if (h == NULL) {
        const char *err = dlerror();
        cb_write_err(err_buf, err_buf_len, err != NULL ? err : "dlopen returned NULL");
        return false;
    }

    cb_api_table tmp;
    memset(&tmp, 0, sizeof(tmp));
    tmp.dl_handle = h;

#define BIND_REQ(name) \
    do { \
        if (!cb_bind_required(h, &tmp.name, sizeof(tmp.name), #name, err_buf, err_buf_len)) { \
            dlclose(h); \
            return false; \
        } \
    } while (0)

#define BIND_OPT(name) cb_bind_optional(h, &tmp.name, sizeof(tmp.name), #name)

    BIND_REQ(ModelCalcerCreate);
    BIND_REQ(ModelCalcerDelete);
    BIND_REQ(GetErrorString);
    BIND_REQ(LoadFullModelFromFile);
    BIND_REQ(LoadFullModelFromBuffer);
    BIND_OPT(LoadFullModelZeroCopy);

    BIND_REQ(EnableGPUEvaluation);
    BIND_REQ(GetSupportedEvaluatorTypes);
    BIND_REQ(SetPredictionType);
    BIND_REQ(SetPredictionTypeString);

    BIND_REQ(GetFloatFeaturesCount);
    BIND_REQ(GetCatFeaturesCount);
    BIND_REQ(GetTextFeaturesCount);
    BIND_OPT(GetEmbeddingFeaturesCount);
    BIND_REQ(GetTreeCount);
    BIND_REQ(GetDimensionsCount);
    BIND_OPT(GetPredictionDimensionsCount);

    BIND_REQ(GetFloatFeatureIndices);
    BIND_REQ(GetCatFeatureIndices);
    BIND_REQ(GetTextFeatureIndices);
    BIND_OPT(GetEmbeddingFeatureIndices);

    BIND_REQ(CheckModelMetadataHasKey);
    BIND_REQ(GetModelInfoValueSize);
    BIND_REQ(GetModelInfoValue);
    BIND_REQ(GetModelUsedFeaturesNames);

    BIND_REQ(GetStringCatFeatureHash);
    BIND_REQ(GetIntegerCatFeatureHash);

    BIND_REQ(CalcModelPredictionFlat);
    BIND_REQ(CalcModelPredictionFlatStaged);
    BIND_REQ(CalcModelPrediction);
    BIND_REQ(CalcModelPredictionStaged);
    BIND_REQ(CalcModelPredictionSingle);
    BIND_REQ(CalcModelPredictionSingleStaged);
    BIND_REQ(CalcModelPredictionText);
    BIND_REQ(CalcModelPredictionTextStaged);
    BIND_REQ(CalcModelPredictionWithHashedCatFeatures);

    BIND_OPT(CalcModelPredictionFlatTransposed);
    BIND_OPT(CalcModelPredictionFlatTransposedStaged);
    BIND_OPT(PredictSpecificClassWithHashedCatFeatures);
    BIND_OPT(CalcModelPredictionTextAndEmbeddings);
    BIND_OPT(CalcModelPredictionTextAndEmbeddingsStaged);
    BIND_OPT(CalcModelPredictionWithHashedCatFeaturesAndTextFeatures);
    BIND_OPT(CalcModelPredictionWithHashedCatFeaturesAndTextAndEmbeddingFeatures);

#undef BIND_REQ
#undef BIND_OPT

    api = tmp;
    return true;
}

bool cb_supports_zero_copy(void) {
    return api.LoadFullModelZeroCopy != NULL;
}

static size_t cb_query_prediction_dims(ModelCalcerHandle *handle) {
    if (api.GetPredictionDimensionsCount != NULL) {
        return api.GetPredictionDimensionsCount(handle);
    }
    return api.GetDimensionsCount(handle);
}

static void cb_fill_model_meta(ModelCalcerHandle *handle, cb_model_meta *out_meta) {
    if (out_meta == NULL) {
        return;
    }
    out_meta->float_features_count = api.GetFloatFeaturesCount(handle);
    out_meta->cat_features_count = api.GetCatFeaturesCount(handle);
    out_meta->text_features_count = api.GetTextFeaturesCount(handle);
    out_meta->embedding_features_count =
        (api.GetEmbeddingFeaturesCount != NULL) ? api.GetEmbeddingFeaturesCount(handle) : 0;
    out_meta->tree_count = api.GetTreeCount(handle);
    out_meta->dimensions_count = api.GetDimensionsCount(handle);
    out_meta->prediction_dimensions_count = cb_query_prediction_dims(handle);
}

ModelCalcerHandle *cb_model_load_buffer(
    const void *buf,
    size_t buf_len,
    cb_model_meta *out_meta,
    char *err_buf,
    size_t err_buf_len
) {
    ModelCalcerHandle *h = api.ModelCalcerCreate();
    if (h == NULL) {
        cb_write_err(err_buf, err_buf_len, "ModelCalcerCreate returned NULL");
        return NULL;
    }
    if (!api.LoadFullModelFromBuffer(h, buf, buf_len)) {
        cb_copy_last_error(err_buf, err_buf_len);
        api.ModelCalcerDelete(h);
        return NULL;
    }
    cb_fill_model_meta(h, out_meta);
    return h;
}

ModelCalcerHandle *cb_model_load_zero_copy(
    const void *buf,
    size_t buf_len,
    cb_model_meta *out_meta,
    int *out_unsupported,
    char *err_buf,
    size_t err_buf_len
) {
    *out_unsupported = 0;
    if (api.LoadFullModelZeroCopy == NULL) {
        *out_unsupported = 1;
        cb_write_err(err_buf, err_buf_len, "LoadFullModelZeroCopy is not supported by loaded libcatboostmodel (requires >= 1.2.9)");
        return NULL;
    }
    ModelCalcerHandle *h = api.ModelCalcerCreate();
    if (h == NULL) {
        cb_write_err(err_buf, err_buf_len, "ModelCalcerCreate returned NULL");
        return NULL;
    }
    if (!api.LoadFullModelZeroCopy(h, buf, buf_len)) {
        cb_copy_last_error(err_buf, err_buf_len);
        api.ModelCalcerDelete(h);
        return NULL;
    }
    cb_fill_model_meta(h, out_meta);
    return h;
}

ModelCalcerHandle *cb_model_load_file(
    const char *filename,
    cb_model_meta *out_meta,
    char *err_buf,
    size_t err_buf_len
) {
    ModelCalcerHandle *h = api.ModelCalcerCreate();
    if (h == NULL) {
        cb_write_err(err_buf, err_buf_len, "ModelCalcerCreate returned NULL");
        return NULL;
    }
    if (!api.LoadFullModelFromFile(h, filename)) {
        cb_copy_last_error(err_buf, err_buf_len);
        api.ModelCalcerDelete(h);
        return NULL;
    }
    cb_fill_model_meta(h, out_meta);
    return h;
}

void cb_model_delete(ModelCalcerHandle *handle) {
    if (handle != NULL && api.ModelCalcerDelete != NULL) {
        api.ModelCalcerDelete(handle);
    }
}

cb_dims_result cb_set_prediction_type(
    ModelCalcerHandle *handle,
    int pred_type,
    char *err_buf,
    size_t err_buf_len
) {
    cb_dims_result res = {0, 0};
    if (!api.SetPredictionType(handle, (enum EApiPredictionType)pred_type)) {
        cb_copy_last_error(err_buf, err_buf_len);
        return res;
    }
    res.ok = 1;
    if (api.GetPredictionDimensionsCount != NULL) {
        res.dims = api.GetPredictionDimensionsCount(handle);
    } else if (pred_type == (int)APT_RMSE_WITH_UNCERTAINTY) {
        res.dims = 2;
    } else if (pred_type == (int)APT_CLASS) {
        res.dims = 1;
    } else {
        res.dims = api.GetDimensionsCount(handle);
    }
    return res;
}

cb_dims_result cb_set_prediction_type_string(
    ModelCalcerHandle *handle,
    const char *pred_type_str,
    char *err_buf,
    size_t err_buf_len
) {
    cb_dims_result res = {0, 0};
    if (!api.SetPredictionTypeString(handle, pred_type_str)) {
        cb_copy_last_error(err_buf, err_buf_len);
        return res;
    }
    res.ok = 1;
    if (api.GetPredictionDimensionsCount != NULL) {
        res.dims = api.GetPredictionDimensionsCount(handle);
    } else if (strcmp(pred_type_str, "RMSEWithUncertainty") == 0) {
        res.dims = 2;
    } else if (strcmp(pred_type_str, "Class") == 0) {
        res.dims = 1;
    } else {
        res.dims = api.GetDimensionsCount(handle);
    }
    return res;
}

bool cb_get_supported_evaluators(
    ModelCalcerHandle *handle,
    int **out_types,
    size_t *out_count,
    char *err_buf,
    size_t err_buf_len
) {
    enum ECatBoostApiFormulaEvaluatorType *raw = NULL;
    size_t count = 0;
    if (!api.GetSupportedEvaluatorTypes(handle, &raw, &count)) {
        cb_copy_last_error(err_buf, err_buf_len);
        return false;
    }
    int *copied = NULL;
    if (count > 0 && raw != NULL) {
        size_t alloc_bytes = 0;
        if (!cb_mul_size(count, sizeof(int), &alloc_bytes)) {
            free(raw);
            cb_write_err(err_buf, err_buf_len, "evaluator types size overflow");
            return false;
        }
        copied = (int *)malloc(alloc_bytes);
        if (copied == NULL) {
            free(raw);
            cb_write_err(err_buf, err_buf_len, "out of memory allocating evaluator types");
            return false;
        }
        for (size_t i = 0; i < count; i++) {
            copied[i] = (int)raw[i];
        }
    }
    if (raw != NULL) {
        free(raw);
    }
    *out_types = copied;
    *out_count = count;
    return true;
}

bool cb_enable_gpu(
    ModelCalcerHandle *handle,
    int device_id,
    char *err_buf,
    size_t err_buf_len
) {
    if (!api.EnableGPUEvaluation(handle, device_id)) {
        cb_copy_last_error(err_buf, err_buf_len);
        return false;
    }
    return true;
}

bool cb_get_float_feature_indices(
    ModelCalcerHandle *handle,
    size_t **out_indices,
    size_t *out_count,
    char *err_buf,
    size_t err_buf_len
) {
    *out_indices = NULL;
    *out_count = 0;
    if (!api.GetFloatFeatureIndices(handle, out_indices, out_count)) {
        cb_copy_last_error(err_buf, err_buf_len);
        return false;
    }
    return true;
}

bool cb_get_cat_feature_indices(
    ModelCalcerHandle *handle,
    size_t **out_indices,
    size_t *out_count,
    char *err_buf,
    size_t err_buf_len
) {
    *out_indices = NULL;
    *out_count = 0;
    if (!api.GetCatFeatureIndices(handle, out_indices, out_count)) {
        cb_copy_last_error(err_buf, err_buf_len);
        return false;
    }
    return true;
}

bool cb_get_text_feature_indices(
    ModelCalcerHandle *handle,
    size_t **out_indices,
    size_t *out_count,
    char *err_buf,
    size_t err_buf_len
) {
    *out_indices = NULL;
    *out_count = 0;
    if (!api.GetTextFeatureIndices(handle, out_indices, out_count)) {
        cb_copy_last_error(err_buf, err_buf_len);
        return false;
    }
    return true;
}

cb_status cb_get_embedding_feature_indices(
    ModelCalcerHandle *handle,
    size_t **out_indices,
    size_t *out_count,
    char *err_buf,
    size_t err_buf_len
) {
    *out_indices = NULL;
    *out_count = 0;
    if (api.GetEmbeddingFeatureIndices == NULL) {
        cb_write_err(err_buf, err_buf_len, "GetEmbeddingFeatureIndices is not supported by loaded libcatboostmodel");
        return CB_ERR_UNSUPPORTED;
    }
    if (!api.GetEmbeddingFeatureIndices(handle, out_indices, out_count)) {
        cb_copy_last_error(err_buf, err_buf_len);
        return CB_ERR;
    }
    return CB_OK;
}

bool cb_get_used_feature_names(
    ModelCalcerHandle *handle,
    char ***out_names,
    size_t *out_count,
    char *err_buf,
    size_t err_buf_len
) {
    *out_names = NULL;
    *out_count = 0;
    if (!api.GetModelUsedFeaturesNames(handle, out_names, out_count)) {
        cb_copy_last_error(err_buf, err_buf_len);
        return false;
    }
    return true;
}

void cb_free_feature_names(char **names, size_t count) {
    if (names == NULL) {
        return;
    }
    for (size_t i = 0; i < count; i++) {
        free(names[i]);
    }
    free(names);
}

bool cb_has_metadata_key(
    ModelCalcerHandle *handle,
    const char *key_ptr,
    size_t key_len
) {
    static const char empty_key = '\0';
    const char *k = (key_ptr != NULL) ? key_ptr : &empty_key;
    return api.CheckModelMetadataHasKey(handle, k, key_len);
}

cb_info_view cb_lookup_info_value(
    ModelCalcerHandle *handle,
    const char *key_ptr,
    size_t key_len
) {
    cb_info_view view = {NULL, 0, 0};
    static const char empty_key = '\0';
    const char *k = (key_ptr != NULL) ? key_ptr : &empty_key;
    if (!api.CheckModelMetadataHasKey(handle, k, key_len)) {
        return view;
    }
    view.len = api.GetModelInfoValueSize(handle, k, key_len);
    view.ptr = api.GetModelInfoValue(handle, k, key_len);
    view.found = (view.ptr != NULL) ? 1 : 0;
    return view;
}

int32_t cb_hash_cat_string(const char *data, size_t len) {
    static const char empty_str = '\0';
    const char *p = (data != NULL) ? data : &empty_str;
    return (int32_t)api.GetStringCatFeatureHash(p, len);
}

void cb_hash_cat_strings_batch(
    const char *packed_data,
    const size_t *lengths,
    size_t count,
    int32_t *out_hashes
) {
    static const char empty_str = '\0';
    const char *base = (packed_data != NULL) ? packed_data : &empty_str;
    size_t offset = 0;
    for (size_t i = 0; i < count; i++) {
        size_t len = lengths[i];
        const char *ptr = (len > 0) ? (base + offset) : &empty_str;
        out_hashes[i] = (int32_t)api.GetStringCatFeatureHash(ptr, len);
        offset += len;
    }
}

int32_t cb_hash_cat_int(long long val) {
    return (int32_t)api.GetIntegerCatFeatureHash(val);
}

bool cb_predict_flat_hashed(
    ModelCalcerHandle *handle,
    size_t doc_count,
    const float *flat_floats,
    size_t float_count,
    const int32_t *flat_cat_hashes,
    size_t cat_count,
    double *result,
    size_t result_size,
    char *err_buf,
    size_t err_buf_len
) {
    if (doc_count == 0) {
        return true;
    }

    const float *stack_float_rows[CB_STACK_DOCS];
    const int *stack_cat_rows[CB_STACK_DOCS];

    void *heap_mem = NULL;
    const float **float_rows = stack_float_rows;
    const int **cat_rows = NULL;

    if (doc_count > CB_STACK_DOCS) {
        size_t float_bytes = 0;
        size_t bytes = 0;
        if (!cb_mul_size(doc_count, sizeof(const float *), &float_bytes)) {
            cb_write_err(err_buf, err_buf_len, "batch size overflow allocating float row pointers");
            return false;
        }
        bytes = float_bytes;
        if (cat_count > 0) {
            size_t cat_bytes = 0;
            if (!cb_mul_size(doc_count, sizeof(const int *), &cat_bytes) ||
                !cb_add_size(bytes, cat_bytes, &bytes)) {
                cb_write_err(err_buf, err_buf_len, "batch size overflow allocating categorical row pointers");
                return false;
            }
        }
        heap_mem = malloc(bytes);
        if (heap_mem == NULL) {
            cb_write_err(err_buf, err_buf_len, "out of memory allocating batch row pointers");
            return false;
        }
        float_rows = (const float **)heap_mem;
        if (cat_count > 0) {
            cat_rows = (const int **)((char *)heap_mem + float_bytes);
        }
    } else if (cat_count > 0) {
        cat_rows = stack_cat_rows;
    }

    if (float_count > 0 && flat_floats != NULL) {
        for (size_t d = 0; d < doc_count; d++) {
            float_rows[d] = flat_floats + d * float_count;
        }
    } else {
        for (size_t d = 0; d < doc_count; d++) {
            float_rows[d] = NULL;
        }
    }

    if (cat_count > 0) {
        const int *cats_base = (const int *)flat_cat_hashes;
        for (size_t d = 0; d < doc_count; d++) {
            cat_rows[d] = cats_base + d * cat_count;
        }
    }

    bool ok = api.CalcModelPredictionWithHashedCatFeatures(
        handle,
        doc_count,
        float_rows,
        float_count,
        cat_rows,
        cat_count,
        result,
        result_size
    );
    if (!ok) {
        cb_copy_last_error(err_buf, err_buf_len);
    }
    if (heap_mem != NULL) {
        free(heap_mem);
    }
    return ok;
}

bool cb_predict_flat_staged(
    ModelCalcerHandle *handle,
    size_t doc_count,
    size_t tree_start,
    size_t tree_end,
    const float *flat_floats,
    size_t float_count,
    double *result,
    size_t result_size,
    char *err_buf,
    size_t err_buf_len
) {
    if (doc_count == 0) {
        return true;
    }

    const float *stack_float_rows[CB_STACK_DOCS];
    const float **float_rows = stack_float_rows;

    if (doc_count > CB_STACK_DOCS) {
        size_t bytes = 0;
        if (!cb_mul_size(doc_count, sizeof(const float *), &bytes)) {
            cb_write_err(err_buf, err_buf_len, "batch size overflow allocating staged row pointers");
            return false;
        }
        float_rows = (const float **)malloc(bytes);
        if (float_rows == NULL) {
            cb_write_err(err_buf, err_buf_len, "out of memory allocating staged row pointers");
            return false;
        }
    }

    if (float_count > 0 && flat_floats != NULL) {
        for (size_t d = 0; d < doc_count; d++) {
            float_rows[d] = flat_floats + d * float_count;
        }
    } else {
        for (size_t d = 0; d < doc_count; d++) {
            float_rows[d] = NULL;
        }
    }

    bool ok = api.CalcModelPredictionStaged(
        handle,
        doc_count,
        tree_start,
        tree_end,
        float_rows,
        float_count,
        NULL,
        0,
        result,
        result_size
    );
    if (!ok) {
        cb_copy_last_error(err_buf, err_buf_len);
    }
    if (float_rows != stack_float_rows) {
        free((void *)float_rows);
    }
    return ok;
}

cb_status cb_predict_flat_transposed(
    ModelCalcerHandle *handle,
    size_t doc_count,
    int use_staged,
    size_t tree_start,
    size_t tree_end,
    const float *flat_col_floats,
    size_t float_count,
    double *result,
    size_t result_size,
    char *err_buf,
    size_t err_buf_len
) {
    if ((!use_staged && api.CalcModelPredictionFlatTransposed == NULL) ||
        (use_staged && api.CalcModelPredictionFlatTransposedStaged == NULL)) {
        cb_write_err(err_buf, err_buf_len, "transposed prediction symbols are not supported by loaded libcatboostmodel");
        return CB_ERR_UNSUPPORTED;
    }
    if (doc_count == 0) {
        return CB_OK;
    }

    const float *stack_cols[CB_STACK_DOCS];
    const float **feature_cols = stack_cols;

    if (float_count > CB_STACK_DOCS) {
        size_t bytes = 0;
        if (!cb_mul_size(float_count, sizeof(const float *), &bytes)) {
            cb_write_err(err_buf, err_buf_len, "feature count overflow allocating transposed column pointers");
            return CB_ERR;
        }
        feature_cols = (const float **)malloc(bytes);
        if (feature_cols == NULL) {
            cb_write_err(err_buf, err_buf_len, "out of memory allocating transposed column pointers");
            return CB_ERR;
        }
    }

    if (float_count > 0 && flat_col_floats != NULL) {
        for (size_t f = 0; f < float_count; f++) {
            feature_cols[f] = flat_col_floats + f * doc_count;
        }
    }

    bool ok = false;
    if (use_staged) {
        ok = api.CalcModelPredictionFlatTransposedStaged(
            handle,
            doc_count,
            tree_start,
            tree_end,
            (float_count > 0) ? feature_cols : NULL,
            float_count,
            result,
            result_size
        );
    } else {
        ok = api.CalcModelPredictionFlatTransposed(
            handle,
            doc_count,
            (float_count > 0) ? feature_cols : NULL,
            float_count,
            result,
            result_size
        );
    }
    if (!ok) {
        cb_copy_last_error(err_buf, err_buf_len);
    }
    if (feature_cols != stack_cols) {
        free((void *)feature_cols);
    }
    return ok ? CB_OK : CB_ERR;
}

cb_status cb_predict_specific_class_hashed(
    ModelCalcerHandle *handle,
    size_t doc_count,
    const float *flat_floats,
    size_t float_count,
    const int32_t *flat_cat_hashes,
    size_t cat_count,
    int class_id,
    double *result,
    size_t result_size,
    char *err_buf,
    size_t err_buf_len
) {
    if (api.PredictSpecificClassWithHashedCatFeatures == NULL) {
        cb_write_err(err_buf, err_buf_len, "PredictSpecificClassWithHashedCatFeatures is not supported by loaded libcatboostmodel");
        return CB_ERR_UNSUPPORTED;
    }
    if (doc_count == 0) {
        return CB_OK;
    }

    const float *stack_float_rows[CB_STACK_DOCS];
    const int *stack_cat_rows[CB_STACK_DOCS];

    void *heap_mem = NULL;
    const float **float_rows = stack_float_rows;
    const int **cat_rows = NULL;

    if (doc_count > CB_STACK_DOCS) {
        size_t float_bytes = 0;
        size_t bytes = 0;
        if (!cb_mul_size(doc_count, sizeof(const float *), &float_bytes)) {
            cb_write_err(err_buf, err_buf_len, "batch size overflow allocating float row pointers");
            return CB_ERR;
        }
        bytes = float_bytes;
        if (cat_count > 0) {
            size_t cat_bytes = 0;
            if (!cb_mul_size(doc_count, sizeof(const int *), &cat_bytes) ||
                !cb_add_size(bytes, cat_bytes, &bytes)) {
                cb_write_err(err_buf, err_buf_len, "batch size overflow allocating categorical row pointers");
                return CB_ERR;
            }
        }
        heap_mem = malloc(bytes);
        if (heap_mem == NULL) {
            cb_write_err(err_buf, err_buf_len, "out of memory allocating batch row pointers");
            return CB_ERR;
        }
        float_rows = (const float **)heap_mem;
        if (cat_count > 0) {
            cat_rows = (const int **)((char *)heap_mem + float_bytes);
        }
    } else if (cat_count > 0) {
        cat_rows = stack_cat_rows;
    }

    if (float_count > 0 && flat_floats != NULL) {
        for (size_t d = 0; d < doc_count; d++) {
            float_rows[d] = flat_floats + d * float_count;
        }
    } else {
        for (size_t d = 0; d < doc_count; d++) {
            float_rows[d] = NULL;
        }
    }

    if (cat_count > 0) {
        const int *cats_base = (const int *)flat_cat_hashes;
        for (size_t d = 0; d < doc_count; d++) {
            cat_rows[d] = cats_base + d * cat_count;
        }
    }

    bool ok = api.PredictSpecificClassWithHashedCatFeatures(
        handle,
        doc_count,
        float_rows,
        float_count,
        cat_rows,
        cat_count,
        class_id,
        result,
        result_size
    );
    if (!ok) {
        cb_copy_last_error(err_buf, err_buf_len);
    }
    if (heap_mem != NULL) {
        free(heap_mem);
    }
    return ok ? CB_OK : CB_ERR;
}

cb_status cb_predict_specific_class_packed_cats(
    ModelCalcerHandle *handle,
    size_t doc_count,
    const float *flat_floats,
    size_t float_count,
    const char *cat_packed,
    const size_t *cat_lengths,
    size_t cat_count,
    int class_id,
    double *result,
    size_t result_size,
    char *err_buf,
    size_t err_buf_len
) {
    if (api.PredictSpecificClassWithHashedCatFeatures == NULL) {
        cb_write_err(err_buf, err_buf_len, "PredictSpecificClassWithHashedCatFeatures is not supported by loaded libcatboostmodel");
        return CB_ERR_UNSUPPORTED;
    }
    if (doc_count == 0) {
        return CB_OK;
    }

    size_t float_ptr_bytes = 0;
    size_t cat_ptr_bytes = 0;
    size_t total_cells = 0;
    size_t hash_bytes = 0;
    size_t total_bytes = 0;

    if (!cb_mul_size(doc_count, sizeof(const float *), &float_ptr_bytes) ||
        !cb_mul_size(doc_count, sizeof(const int *), &cat_ptr_bytes) ||
        !cb_mul_size(doc_count, cat_count, &total_cells) ||
        !cb_mul_size(total_cells, sizeof(int), &hash_bytes) ||
        !cb_add_size(float_ptr_bytes, cat_ptr_bytes, &total_bytes) ||
        !cb_add_size(total_bytes, hash_bytes, &total_bytes)) {
        cb_write_err(err_buf, err_buf_len, "batch size overflow in specific class packed table");
        return CB_ERR;
    }

    _Alignas(max_align_t) char stack_scratch[4096];
    char *scratch = stack_scratch;
    if (total_bytes > sizeof(stack_scratch)) {
        scratch = (char *)malloc(total_bytes);
        if (scratch == NULL) {
            cb_write_err(err_buf, err_buf_len, "out of memory allocating specific class packed table");
            return CB_ERR;
        }
    }

    const float **float_rows = (const float **)scratch;
    const int **cat_rows = (const int **)(scratch + float_ptr_bytes);
    int *hashes = (int *)(scratch + float_ptr_bytes + cat_ptr_bytes);

    if (float_count > 0 && flat_floats != NULL) {
        for (size_t d = 0; d < doc_count; d++) {
            float_rows[d] = flat_floats + d * float_count;
        }
    } else {
        for (size_t d = 0; d < doc_count; d++) {
            float_rows[d] = NULL;
        }
    }

    static const char empty_str = '\0';
    const char *base = (cat_packed != NULL) ? cat_packed : &empty_str;
    int empty_hash = api.GetStringCatFeatureHash(&empty_str, 0);

    const char *prev_ptr[CB_COL_CACHE_SLOTS];
    size_t prev_len[CB_COL_CACHE_SLOTS];
    int prev_hash[CB_COL_CACHE_SLOTS];
    unsigned char have_prev[CB_COL_CACHE_SLOTS];
    memset(have_prev, 0, sizeof(have_prev));

    size_t byte_pos = 0;
    size_t cell = 0;
    for (size_t d = 0; d < doc_count; d++) {
        cat_rows[d] = hashes + d * cat_count;
        for (size_t c = 0; c < cat_count; c++) {
            size_t len = cat_lengths[cell];
            int h;
            if (len == 0) {
                h = empty_hash;
            } else {
                const char *s = base + byte_pos;
                byte_pos += len;
                if (c < CB_COL_CACHE_SLOTS && have_prev[c] && prev_len[c] == len && memcmp(prev_ptr[c], s, len) == 0) {
                    h = prev_hash[c];
                } else {
                    h = api.GetStringCatFeatureHash(s, len);
                    if (c < CB_COL_CACHE_SLOTS) {
                        prev_ptr[c] = s;
                        prev_len[c] = len;
                        prev_hash[c] = h;
                        have_prev[c] = 1;
                    }
                }
            }
            hashes[cell] = h;
            cell++;
        }
    }

    bool ok = api.PredictSpecificClassWithHashedCatFeatures(
        handle,
        doc_count,
        float_rows,
        float_count,
        cat_rows,
        cat_count,
        class_id,
        result,
        result_size
    );
    if (!ok) {
        cb_copy_last_error(err_buf, err_buf_len);
    }
    if (scratch != stack_scratch) {
        free(scratch);
    }
    return ok ? CB_OK : CB_ERR;
}

bool cb_predict_packed_cats(
    ModelCalcerHandle *handle,
    size_t doc_count,
    const float *flat_floats,
    size_t float_count,
    const char *cat_packed,
    const size_t *cat_lengths,
    size_t cat_count,
    double *result,
    size_t result_size,
    char *err_buf,
    size_t err_buf_len
) {
    if (doc_count == 0) {
        return true;
    }

    size_t float_ptr_bytes = 0;
    size_t cat_ptr_bytes = 0;
    size_t total_cells = 0;
    size_t hash_bytes = 0;
    size_t total_bytes = 0;

    if (!cb_mul_size(doc_count, sizeof(const float *), &float_ptr_bytes) ||
        !cb_mul_size(doc_count, sizeof(const int *), &cat_ptr_bytes) ||
        !cb_mul_size(doc_count, cat_count, &total_cells) ||
        !cb_mul_size(total_cells, sizeof(int), &hash_bytes) ||
        !cb_add_size(float_ptr_bytes, cat_ptr_bytes, &total_bytes) ||
        !cb_add_size(total_bytes, hash_bytes, &total_bytes)) {
        cb_write_err(err_buf, err_buf_len, "batch size overflow in packed categorical table");
        return false;
    }

    _Alignas(max_align_t) char stack_scratch[4096];
    char *scratch = stack_scratch;
    if (total_bytes > sizeof(stack_scratch)) {
        scratch = (char *)malloc(total_bytes);
        if (scratch == NULL) {
            cb_write_err(err_buf, err_buf_len, "out of memory allocating packed categorical table");
            return false;
        }
    }

    const float **float_rows = (const float **)scratch;
    const int **cat_rows = (const int **)(scratch + float_ptr_bytes);
    int *hashes = (int *)(scratch + float_ptr_bytes + cat_ptr_bytes);

    if (float_count > 0 && flat_floats != NULL) {
        for (size_t d = 0; d < doc_count; d++) {
            float_rows[d] = flat_floats + d * float_count;
        }
    } else {
        for (size_t d = 0; d < doc_count; d++) {
            float_rows[d] = NULL;
        }
    }

    static const char empty_str = '\0';
    const char *base = (cat_packed != NULL) ? cat_packed : &empty_str;
    int empty_hash = api.GetStringCatFeatureHash(&empty_str, 0);

    const char *prev_ptr[CB_COL_CACHE_SLOTS];
    size_t prev_len[CB_COL_CACHE_SLOTS];
    int prev_hash[CB_COL_CACHE_SLOTS];
    unsigned char have_prev[CB_COL_CACHE_SLOTS];
    memset(have_prev, 0, sizeof(have_prev));

    size_t byte_pos = 0;
    size_t cell = 0;
    for (size_t d = 0; d < doc_count; d++) {
        cat_rows[d] = hashes + d * cat_count;
        for (size_t c = 0; c < cat_count; c++) {
            size_t len = cat_lengths[cell];
            int h;
            if (len == 0) {
                h = empty_hash;
            } else {
                const char *s = base + byte_pos;
                byte_pos += len;
                if (c < CB_COL_CACHE_SLOTS && have_prev[c] && prev_len[c] == len && memcmp(prev_ptr[c], s, len) == 0) {
                    h = prev_hash[c];
                } else {
                    h = api.GetStringCatFeatureHash(s, len);
                    if (c < CB_COL_CACHE_SLOTS) {
                        prev_ptr[c] = s;
                        prev_len[c] = len;
                        prev_hash[c] = h;
                        have_prev[c] = 1;
                    }
                }
            }
            hashes[cell] = h;
            cell++;
        }
    }

    bool ok = api.CalcModelPredictionWithHashedCatFeatures(
        handle,
        doc_count,
        float_rows,
        float_count,
        cat_rows,
        cat_count,
        result,
        result_size
    );
    if (!ok) {
        cb_copy_last_error(err_buf, err_buf_len);
    }
    if (scratch != stack_scratch) {
        free(scratch);
    }
    return ok;
}

cb_status cb_predict_ex(
    ModelCalcerHandle *handle,
    size_t doc_count,
    int use_staged,
    size_t tree_start,
    size_t tree_end,
    const float *flat_floats,
    size_t float_count,
    const char *cat_arena,
    const size_t *cat_offsets,
    size_t cat_count,
    const char *text_arena,
    const size_t *text_offsets,
    size_t text_count,
    const float *flat_embeddings,
    const size_t *embedding_dims,
    size_t embedding_count,
    double *result,
    size_t result_size,
    char *err_buf,
    size_t err_buf_len
) {
    if (doc_count == 0) {
        return CB_OK;
    }

    if (embedding_count > 0) {
        if ((!use_staged && api.CalcModelPredictionTextAndEmbeddings == NULL) ||
            (use_staged && api.CalcModelPredictionTextAndEmbeddingsStaged == NULL)) {
            cb_write_err(err_buf, err_buf_len, "embedding inference symbols are not supported by loaded libcatboostmodel");
            return CB_ERR_UNSUPPORTED;
        }
    }

    bool need_cat_rows = (cat_count > 0) || (text_count > 0) || (embedding_count > 0);
    bool need_text_rows = (text_count > 0) || (embedding_count > 0);
    bool need_emb_rows = (embedding_count > 0);

    size_t total_bytes = 0;
    size_t part = 0;
    size_t cells = 0;
    if (!cb_mul_size(doc_count, sizeof(const float *), &total_bytes)) {
        cb_write_err(err_buf, err_buf_len, "batch size overflow");
        return CB_ERR;
    }
    if (need_cat_rows) {
        if (!cb_mul_size(doc_count, sizeof(const char **), &part) ||
            !cb_add_size(total_bytes, part, &total_bytes) ||
            !cb_mul_size(doc_count, cat_count, &cells) ||
            !cb_mul_size(cells, sizeof(const char *), &part) ||
            !cb_add_size(total_bytes, part, &total_bytes)) {
            cb_write_err(err_buf, err_buf_len, "batch size overflow in categorical table");
            return CB_ERR;
        }
    }
    if (need_text_rows) {
        if (!cb_mul_size(doc_count, sizeof(const char **), &part) ||
            !cb_add_size(total_bytes, part, &total_bytes) ||
            !cb_mul_size(doc_count, text_count, &cells) ||
            !cb_mul_size(cells, sizeof(const char *), &part) ||
            !cb_add_size(total_bytes, part, &total_bytes)) {
            cb_write_err(err_buf, err_buf_len, "batch size overflow in text table");
            return CB_ERR;
        }
    }
    if (need_emb_rows) {
        if (!cb_mul_size(doc_count, sizeof(const float **), &part) ||
            !cb_add_size(total_bytes, part, &total_bytes) ||
            !cb_mul_size(doc_count, embedding_count, &cells) ||
            !cb_mul_size(cells, sizeof(const float *), &part) ||
            !cb_add_size(total_bytes, part, &total_bytes)) {
            cb_write_err(err_buf, err_buf_len, "batch size overflow in embedding table");
            return CB_ERR;
        }
    }

    _Alignas(max_align_t) char stack_scratch[4096];
    char *scratch = stack_scratch;
    if (total_bytes > sizeof(stack_scratch)) {
        scratch = (char *)malloc(total_bytes);
        if (scratch == NULL) {
            cb_write_err(err_buf, err_buf_len, "out of memory allocating batch pointer tables");
            return CB_ERR;
        }
    }

    char *cursor = scratch;

    const float **float_rows = (const float **)cursor;
    cursor += doc_count * sizeof(const float *);
    if (float_count > 0 && flat_floats != NULL) {
        for (size_t d = 0; d < doc_count; d++) {
            float_rows[d] = flat_floats + d * float_count;
        }
    } else {
        for (size_t d = 0; d < doc_count; d++) {
            float_rows[d] = NULL;
        }
    }

    const char ***cat_rows = NULL;
    if (need_cat_rows) {
        cat_rows = (const char ***)cursor;
        cursor += doc_count * sizeof(const char **);
        if (cat_count > 0) {
            const char **cat_ptrs = (const char **)cursor;
            cursor += doc_count * cat_count * sizeof(const char *);
            size_t total_cats = doc_count * cat_count;
            for (size_t k = 0; k < total_cats; k++) {
                cat_ptrs[k] = cat_arena + cat_offsets[k];
            }
            for (size_t d = 0; d < doc_count; d++) {
                cat_rows[d] = cat_ptrs + d * cat_count;
            }
        } else {
            for (size_t d = 0; d < doc_count; d++) {
                cat_rows[d] = NULL;
            }
        }
    }

    const char ***text_rows = NULL;
    if (need_text_rows) {
        text_rows = (const char ***)cursor;
        cursor += doc_count * sizeof(const char **);
        if (text_count > 0) {
            const char **text_ptrs = (const char **)cursor;
            cursor += doc_count * text_count * sizeof(const char *);
            size_t total_texts = doc_count * text_count;
            for (size_t k = 0; k < total_texts; k++) {
                text_ptrs[k] = text_arena + text_offsets[k];
            }
            for (size_t d = 0; d < doc_count; d++) {
                text_rows[d] = text_ptrs + d * text_count;
            }
        } else {
            for (size_t d = 0; d < doc_count; d++) {
                text_rows[d] = NULL;
            }
        }
    }

    const float ***emb_rows = NULL;
    if (need_emb_rows) {
        emb_rows = (const float ***)cursor;
        cursor += doc_count * sizeof(const float **);
        const float **emb_ptrs = (const float **)cursor;
        cursor += doc_count * embedding_count * sizeof(const float *);

        const float *emb_val_cursor = flat_embeddings;
        for (size_t d = 0; d < doc_count; d++) {
            const float **doc_embs = emb_ptrs + d * embedding_count;
            for (size_t e = 0; e < embedding_count; e++) {
                doc_embs[e] = emb_val_cursor;
                emb_val_cursor += embedding_dims[e];
            }
            emb_rows[d] = doc_embs;
        }
    }

    bool ok = false;
    if (embedding_count > 0) {
        if (use_staged) {
            ok = api.CalcModelPredictionTextAndEmbeddingsStaged(
                handle, doc_count, tree_start, tree_end,
                float_rows, float_count,
                cat_rows, cat_count,
                text_rows, text_count,
                emb_rows, (size_t *)embedding_dims, embedding_count,
                result, result_size
            );
        } else {
            ok = api.CalcModelPredictionTextAndEmbeddings(
                handle, doc_count,
                float_rows, float_count,
                cat_rows, cat_count,
                text_rows, text_count,
                emb_rows, (size_t *)embedding_dims, embedding_count,
                result, result_size
            );
        }
    } else if (text_count > 0) {
        if (use_staged) {
            ok = api.CalcModelPredictionTextStaged(
                handle, doc_count, tree_start, tree_end,
                float_rows, float_count,
                cat_rows, cat_count,
                text_rows, text_count,
                result, result_size
            );
        } else {
            ok = api.CalcModelPredictionText(
                handle, doc_count,
                float_rows, float_count,
                cat_rows, cat_count,
                text_rows, text_count,
                result, result_size
            );
        }
    } else {
        if (use_staged) {
            ok = api.CalcModelPredictionStaged(
                handle, doc_count, tree_start, tree_end,
                float_rows, float_count,
                cat_rows, cat_count,
                result, result_size
            );
        } else {
            ok = api.CalcModelPrediction(
                handle, doc_count,
                float_rows, float_count,
                cat_rows, cat_count,
                result, result_size
            );
        }
    }

    if (!ok) {
        cb_copy_last_error(err_buf, err_buf_len);
    }
    if (scratch != stack_scratch) {
        free(scratch);
    }
    return ok ? CB_OK : CB_ERR;
}
