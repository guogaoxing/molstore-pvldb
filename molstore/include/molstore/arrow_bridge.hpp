#pragma once

#include "molstore/engine.hpp"
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

// Official Apache Arrow C Data Interface & C Stream Interface ABI (zero external headers required!)
#ifndef ARROW_C_DATA_INTERFACE
#define ARROW_C_DATA_INTERFACE
#define ARROW_FLAG_DICTIONARY_ORDERED 1
#define ARROW_FLAG_NULLABLE 2
#define ARROW_FLAG_MAP_KEYS_SORTED 4

struct ArrowSchema {
    const char* format;
    const char* name;
    const char* metadata;
    int64_t flags;
    int64_t n_children;
    struct ArrowSchema** children;
    struct ArrowSchema* dictionary;
    void (*release)(struct ArrowSchema*);
    void* private_data;
};

struct ArrowArray {
    int64_t length;
    int64_t null_count;
    int64_t offset;
    int64_t n_buffers;
    int64_t n_children;
    const void** buffers;
    struct ArrowArray** children;
    struct ArrowArray* dictionary;
    void (*release)(struct ArrowArray*);
    void* private_data;
};
#endif

#ifndef ARROW_C_STREAM_INTERFACE
#define ARROW_C_STREAM_INTERFACE
struct ArrowArrayStream {
    int (*get_schema)(struct ArrowArrayStream*, struct ArrowSchema* out);
    int (*get_next)(struct ArrowArrayStream*, struct ArrowArray* out);
    const char* (*get_last_error)(struct ArrowArrayStream*);
    void (*release)(struct ArrowArrayStream*);
    void* private_data;
};
#endif

namespace molstore {

// Export MolStore tables directly as zero-copy ArrowArrayStream (consumed by DuckDB & PyArrow!)
ArrowArrayStream* export_entries_stream(const MolStoreEngine& engine);
ArrowArrayStream* export_chains_stream(const MolStoreEngine& engine);
ArrowArrayStream* export_entities_stream(const MolStoreEngine& engine);
ArrowArrayStream* export_modres_stream(const MolStoreEngine& engine);
ArrowArrayStream* export_symops_stream(const MolStoreEngine& engine);

// Export decoded atoms (single entry or batch of entry_indices, with optional column mask / virtual assembly)
ArrowArrayStream* export_atoms_stream(
    const MolStoreEngine& engine,
    const std::vector<uint32_t>& entry_indices,
    uint32_t col_mask = COL_FULL_ATOM_SITE,
    bool restore_row_order = true,
    int32_t asm_local_idx = -1);

ArrowArrayStream* export_anisotrop_stream(
    const MolStoreEngine& engine,
    const std::vector<uint32_t>& entry_indices);

} // namespace molstore
