#pragma once

#import <Metal/Metal.h>

#include <concepts>
#include <cstddef>
#include <initializer_list>

// One entry of bind_buffers: a Metal buffer and a byte offset into it. Converts from a bare buffer (offset 0),
// from a {buffer, offset} pair, and from any type with `buffer` and `offset` members, such as TensorView.
struct BufferBinding {
    __unsafe_unretained id buffer;
    size_t offset;

    BufferBinding(id buffer_) : buffer(buffer_), offset(0) {}

    template <std::integral T>
    BufferBinding(id buffer_, T offset_) : buffer(buffer_), offset(static_cast<size_t>(offset_)) {}

    template <typename T>
        requires requires(const T& t) { t.buffer; t.offset; }
    BufferBinding(const T& t) : buffer(t.buffer), offset(static_cast<size_t>(t.offset)) {}
};

// Binds the buffers to consecutive buffer indices of a compute encoder, starting at first_index.
inline void bind_buffers(id<MTLComputeCommandEncoder> enc, std::initializer_list<BufferBinding> bindings,
                         NSUInteger first_index = 0) {
    NSUInteger index = first_index;
    for (const BufferBinding& b : bindings) {
        [enc setBuffer:(id<MTLBuffer>)b.buffer offset:b.offset atIndex:index++];
    }
}
