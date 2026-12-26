#ifndef CATBOOST_GO_BRIDGE_H_
#define CATBOOST_GO_BRIDGE_H_

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "c_api.h"

typedef enum {
    CB_OK = 0,
    CB_ERR = 1,
    CB_ERR_UNSUPPORTED = 2,
} cb_status;

typedef struct {
    size_t dims;
    int ok;
} cb_dims_result;

typedef struct {
    const char *ptr;
    size_t len;
    int found;
} cb_info_view;

typedef struct {
    size_t float_features_count;
    size_t cat_features_count;
    size_t text_features_count;
    size_t embedding_features_count;
    size_t tree_count;
    size_t dimensions_count;
    size_t prediction_dimensions_count;
} cb_model_meta;

// Dynamic shared library initialization (dlopen + dlsym in one call).
bool cb_load_library(const char *path, char *err_buf, size_t err_buf_len);
bool cb_supports_zero_copy(void);

// Model lifecycle & configuration.
// On failure, err_buf is populated from thread-local GetErrorString() on the same OS thread
// and any temporary ModelCalcerHandle is deleted before returning NULL.
ModelCalcerHandle *cb_model_load_buffer(
    const void *buf,
    size_t buf_len,
    cb_model_meta *out_meta,
    char *err_buf,
    size_t err_buf_len);

ModelCalcerHandle *cb_model_load_zero_copy(
    const void *buf,
    size_t buf_len,
    cb_model_meta *out_meta,
    int *out_unsupported,
    char *err_buf,
    size_t err_buf_len);

ModelCalcerHandle *cb_model_load_file(
    const char *filename,
    cb_model_meta *out_meta,
    char *err_buf,
    size_t err_buf_len);

void cb_model_delete(ModelCalcerHandle *handle);

cb_dims_result cb_set_prediction_type(
    ModelCalcerHandle *handle,
    int pred_type,
    char *err_buf,
    size_t err_buf_len);

cb_dims_result cb_set_prediction_type_string(
    ModelCalcerHandle *handle,
    const char *pred_type_str,
    char *err_buf,
    size_t err_buf_len);

bool cb_get_supported_evaluators(
    ModelCalcerHandle *handle,
    int **out_types,
    size_t *out_count,
    char *err_buf,
    size_t err_buf_len);

bool cb_enable_gpu(
    ModelCalcerHandle *handle,
    int device_id,
    char *err_buf,
    size_t err_buf_len);

// Metadata & feature inspection.
bool cb_get_float_feature_indices(
    ModelCalcerHandle *handle,
    size_t **out_indices,
    size_t *out_count,
    char *err_buf,
    size_t err_buf_len);

bool cb_get_cat_feature_indices(
    ModelCalcerHandle *handle,
    size_t **out_indices,
    size_t *out_count,
    char *err_buf,
    size_t err_buf_len);

bool cb_get_text_feature_indices(
    ModelCalcerHandle *handle,
    size_t **out_indices,
    size_t *out_count,
    char *err_buf,
    size_t err_buf_len);

cb_status cb_get_embedding_feature_indices(
    ModelCalcerHandle *handle,
    size_t **out_indices,
    size_t *out_count,
    char *err_buf,
    size_t err_buf_len);

bool cb_get_used_feature_names(
    ModelCalcerHandle *handle,
    char ***out_names,
    size_t *out_count,
    char *err_buf,
    size_t err_buf_len);

void cb_free_feature_names(char **names, size_t count);

bool cb_has_metadata_key(
    ModelCalcerHandle *handle,
    const char *key_ptr,
    size_t key_len);

cb_info_view cb_lookup_info_value(
    ModelCalcerHandle *handle,
    const char *key_ptr,
    size_t key_len);

// Categorical feature hashing (zero C allocations).
int32_t cb_hash_cat_string(const char *data, size_t len);

void cb_hash_cat_strings_batch(
    const char *packed_data,
    const size_t *lengths,
    size_t count,
    int32_t *out_hashes);

int32_t cb_hash_cat_int(long long val);

// Single-cgocall batch inference entry points.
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
    size_t err_buf_len);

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
    size_t err_buf_len);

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
    size_t err_buf_len);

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
    size_t err_buf_len);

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
    size_t err_buf_len);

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
    size_t err_buf_len);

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
    size_t err_buf_len);

#endif // CATBOOST_GO_BRIDGE_H_
