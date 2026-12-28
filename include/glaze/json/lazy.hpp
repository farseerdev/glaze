// Glaze Library
// For the license information refer to glaze.hpp

#pragma once

#include <cassert>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string_view>
#include <type_traits>
#include <utility>

#include "glaze/util/attributes.hpp"
#include "glaze/core/lazy_streaming_cursor_policy.hpp"
#include "glaze/json/read.hpp"
#include "glaze/json/skip.hpp"
#include "glaze/json/write.hpp"
#include "glaze/util/bit.hpp"
#include "glaze/util/expected.hpp"
#include "glaze/tuplet/tuple.hpp"

namespace glz
{
   // Forward declarations (needed for circular references)
   template <auto Opts>
   struct lazy_document;
   template <auto Opts>
   class lazy_iterator;
   template <auto Opts>
   struct indexed_lazy_view;
   template <auto Opts>
   class indexed_lazy_iterator;

   // ============================================================================
   // Truly Lazy JSON Parser - No upfront processing
   // ============================================================================

   namespace detail
   {
      // Minimal parse context for the scalar (number/bool) read_into fast path.
      //
      // glz::context carries two std::string members (current_file, scratch) that object and
      // string parsing use but that number/bool parsing never touches. Because the context is
      // passed by reference into the parser, some toolchains cannot prove those strings stay
      // untouched and so fail to elide their (empty) construction/destruction — leaving dead
      // std::string setup/teardown on the hottest scalar read path. This heap-free context
      // satisfies is_context and is provably sufficient for num_t/bool_t parsing (which reads
      // only ctx.error/ctx.depth), so nothing is emitted for its lifetime.
      struct scalar_parse_context
      {
         error_code error{};
         uint32_t depth{};
         std::string_view custom_error_message{};
      };
      static_assert(is_context<scalar_parse_context>);

      // Parses one value and leaves `it` at its end: parse<JSON>::op stops there, so nothing
      // has to look for the value's extent first.
      // Scalar (number/bool) parsing touches only ctx.error/ctx.depth, so it runs on a
      // heap-free context (scalar_parse_context) to keep glz::context's two std::string
      // members off the hottest read path, where some toolchains fail to elide their
      // otherwise-dead construction. Objects/strings keep the full context.
      template <auto Opts, class T>
      GLZ_ALWAYS_INLINE error_code parse_lazy_value(T& value, const char*& it, const char* end)
      {
         using ctx_t = std::conditional_t<num_t<T> || bool_t<T> || always_null_t<T>, scalar_parse_context, context>;
         ctx_t ctx{};
         parse<JSON>::op<Opts>(value, ctx, it, end);
         finalize_read_context<Opts>(ctx);
         return ctx.error;
      }

      // Skip string - returns position after closing quote
      template <auto Opts>
      GLZ_ALWAYS_INLINE const char* skip_string_fast(const char* p, const char* end) noexcept
      {
         const char* const start = p;
         ++p; // skip opening quote

         // Find closing quote using memchr (SIMD-optimized in libc)
         while (p < end) {
            const char* q = static_cast<const char*>(std::memchr(p, '"', static_cast<size_t>(end - p)));
            if (!q) [[unlikely]] {
               return end; // unclosed string
            }

            // Count preceding backslashes to check if escaped
            size_t backslashes = 0;
            const char* check = q - 1;
            while (check > start && *check == '\\') {
               ++backslashes;
               --check;
            }

            p = q + 1;
            if ((backslashes & 1) == 0) {
               return p; // even backslashes = real quote
            }
            // odd backslashes = escaped quote, continue searching
         }
         return p;
      }

      // SWAR scan for the next quote or container bracket (end-bounded buffers only).
      GLZ_GNU_CONST_LEAF inline uint64_t lazy_swar_any_bracket_mask(const uint64_t chunk) noexcept
      {
         return glz::has_quote(chunk) | glz::has_char<'['>(chunk) | glz::has_char<']'>(chunk) |
                glz::has_char<'{'>(chunk) | glz::has_char<'}'>(chunk);
      }

      template <bool NullTerminated>
      constexpr std::pair<const char*, const char*> lazy_swar_advance_any_bracket(const char* p,
                                                                                   const char* end) noexcept
      {
         if constexpr (NullTerminated) {
            return {p, end};
         }
#if defined(__clang__) || defined(__GNUC__)
         // Wide portable SIMD via GCC/Clang vector extensions: the compiler lowers this
         // to AVX2/SSE2 on x86 and NEON on ARM for the target arch, with no intrinsics.
         // MSVC's cl.exe lacks vector extensions and falls through to the SWAR loop
         // below (this project builds with clang-cl, which does support them).
         if (!std::is_constant_evaluated()) {
            using vbytes = unsigned char __attribute__((vector_size(32)));
            while (p + 32 <= end) {
               vbytes chunk;
               std::memcpy(&chunk, p, sizeof(chunk));
               const vbytes hits =
                  (chunk == '"') | (chunk == '[') | (chunk == ']') | (chunk == '{') | (chunk == '}');
               std::uint64_t words[4];
               std::memcpy(words, &hits, sizeof(words));
               for (int w = 0; w < 4; ++w) {
                  std::uint64_t bits = words[w];
                  if constexpr (std::endian::native == std::endian::big) {
                     bits = std::byteswap(bits);
                  }
                  if (bits) {
                     p += w * 8 + (glz::countr_zero(bits) >> 3);
                     return {p, end};
                  }
               }
               p += 32;
            }
         }
#endif
         while (p + 8 <= end) {
            uint64_t chunk{};
            std::memcpy(&chunk, p, 8);
            if constexpr (std::endian::native == std::endian::big) {
               chunk = std::byteswap(chunk);
            }
            const uint64_t test = lazy_swar_any_bracket_mask(chunk);
            if (test) {
               p += (glz::countr_zero(test) >> 3);
               return {p, end};
            }
            p += 8;
         }
         return {p, end};
      }

      template <auto Opts>
      GLZ_ALWAYS_INLINE const char* skip_value_lazy(const char* p, const char* end) noexcept;

      // Skip from current position to depth zero (end of enclosing container)
      template <auto Opts>
      GLZ_ALWAYS_INLINE const char* skip_to_depth_zero(const char* p, const char* end, int depth) noexcept
      {
         using enum lazy_char_type;
         while (depth > 0) {
            if constexpr (!Opts.null_terminated && lazy_swar_skip_active(Opts)) {
               std::tie(p, end) = lazy_swar_advance_any_bracket<false>(p, end);
            }

            if constexpr (Opts.null_terminated) {
               if (*p == '\0') break;
            }
            else if (p >= end) {
               break;
            }

            switch (lazy_char_class[uint8_t(*p)]) {
            case quote:
               p = skip_string_fast<Opts>(p, end);
               break;
            case open:
               ++depth;
               ++p;
               break;
            case close:
               --depth;
               ++p;
               break;
            case number:
               ++p;
               if constexpr (Opts.null_terminated) {
                  while (numeric_table[uint8_t(*p)]) ++p;
               }
               else {
                  while (p < end && numeric_table[uint8_t(*p)]) ++p;
               }
               break;
            default:
               ++p;
               break;
            }
         }
         return p;
      }

      // Skip any JSON value - upstream depth logic + SWAR pre-scan on end-bounded buffers
      template <auto Opts>
      GLZ_ALWAYS_INLINE const char* skip_value_lazy(const char* p, const char* end) noexcept
      {
         using enum lazy_char_type;
         if constexpr (!Opts.null_terminated) {
            // Non-null-terminated buffers have no '\0' sentinel, so a caller can reach here
            // with p == end (e.g. a key whose value is missing). Guard the tag dereference.
            if (p >= end) return p;
         }
         switch (*p) {
         case '"':
            return skip_string_fast<Opts>(p, end);
         case 't':
            return p + 4 <= end ? p + 4 : end;
         case 'f':
            return p + 5 <= end ? p + 5 : end;
         case 'n':
            return p + 4 <= end ? p + 4 : end;
         case '[':
         case '{': {
            int depth = 1;
            ++p;

            while (depth > 0) {
               if constexpr (!Opts.null_terminated && lazy_swar_skip_active(Opts)) {
                  std::tie(p, end) = lazy_swar_advance_any_bracket<false>(p, end);
               }

               if constexpr (Opts.null_terminated) {
                  if (*p == '\0') break;
               }
               else if (p >= end) {
                  break;
               }

               switch (lazy_char_class[uint8_t(*p)]) {
               case quote:
                  p = skip_string_fast<Opts>(p, end);
                  break;
               case open:
                  ++depth;
                  ++p;
                  break;
               case close:
                  --depth;
                  ++p;
                  break;
               case number:
                  ++p;
                  if constexpr (Opts.null_terminated) {
                     while (numeric_table[uint8_t(*p)]) ++p;
                  }
                  else {
                     while (p < end && numeric_table[uint8_t(*p)]) ++p;
                  }
                  break;
               default:
                  ++p;
                  break;
               }
            }
            return p;
         }
         default: {
            // Number, or an unrecognized byte.
            const char* const start = p;
            if constexpr (Opts.null_terminated) {
               while (numeric_table[uint8_t(*p)]) ++p;
            }
            else {
               while (p < end && numeric_table[uint8_t(*p)]) ++p;
            }
            // Guarantee forward progress. A byte that begins no valid value (not a string,
            // literal, container, or number - impossible in well-formed JSON) leaves p unmoved,
            // which would spin every caller that skips values in a loop (size(), index(),
            // operator[], iteration) forever on malformed input. Treat it as a one-byte scalar so
            // the scan always advances whenever p < end. Bounded by end because json_end_ is the
            // authoritative message end: a byte within it is safe to step over, while at or past
            // end we must not move (the caller's own p >= end guard then stops the loop). On
            // valid input p is always a real value start, so this branch never fires - no
            // behavior change.
            if (p == start && p < end) ++p;
            return p;
         }
         }
      }

      // Whether a JSON value can start with `c`.
      constexpr bool lazy_value_start(const char c) noexcept
      {
         switch (c) {
         case '{':
         case '[':
         case '"':
         case 't':
         case 'f':
         case 'n':
         case '-':
            return true;
         default:
            return c >= '0' && c <= '9';
         }
      }

      // Whether what is at `p` can be stepped over: a value can start with the byte, and a
      // literal is spelled out as far as the buffer goes. (A skip takes a literal for as long as
      // it should be, and would pass a bracket that follows one that is cut short.)
      GLZ_ALWAYS_INLINE error_code check_value_start(const char* p, const char* end) noexcept
      {
         const auto spelled = [&](const std::string_view literal) {
            const auto n = (std::min)(literal.size(), static_cast<size_t>(end - p));
            return std::memcmp(p, literal.data(), n) == 0;
         };
         if (p >= end) {
            return error_code::none;
         }
         switch (*p) {
         case 't':
            return spelled("true") ? error_code::none : error_code::syntax_error;
         case 'f':
            return spelled("false") ? error_code::none : error_code::syntax_error;
         case 'n':
            return spelled("null") ? error_code::none : error_code::syntax_error;
         default:
            return lazy_value_start(*p) ? error_code::none : error_code::syntax_error;
         }
      }

      // skip_value_lazy for a reader that must not step over what is no value: see
      // check_value_start, whose error goes to `ec` with `p` returned. What a value holds is
      // validated where it is read.
      template <auto Opts>
      GLZ_ALWAYS_INLINE const char* skip_value_lazy(const char* p, const char* end, error_code& ec) noexcept
      {
         if (const auto start = check_value_start(p, end); bool(start)) [[unlikely]] {
            ec = start;
            return p;
         }
         return skip_value_lazy<Opts>(p, end);
      }

      // Opt-in streaming cursor storage (see lazy_streaming_cursor_policy).
      struct lazy_streaming_extent_disabled
      {
         static constexpr void clear() noexcept {}
         static constexpr void set(const char*, const char*, const char*) noexcept {}
         [[nodiscard]] static constexpr bool try_jump(const char*, const char*, const char*&) noexcept
         {
            return false;
         }
      };

      // Shared extent slot: two OffsetT offsets. end_off == 0 means invalid.
      // enabled uses size_t;
      // packed policies use uint32_t on 64-bit (noop alias of enabled on 32-bit).
      template <typename OffsetT, bool WithFallback>
      struct lazy_streaming_extent
      {
         static_assert(std::is_unsigned_v<OffsetT> && !std::is_same_v<OffsetT, bool>);

         OffsetT start_off{};
         OffsetT end_off{};

         void clear() noexcept { end_off = 0; }

         void set(const char* base, const char* start, const char* end) noexcept
         {
            if (!base || start < base || end < start) [[unlikely]] {
               clear();
               return;
            }
            const auto start_off_val = static_cast<std::size_t>(start - base);
            const auto end_off_val = static_cast<std::size_t>(end - base);
            if (end_off_val == 0) [[unlikely]] {
               clear();
               return;
            }
            if constexpr (sizeof(OffsetT) < sizeof(std::size_t)) {
               static constexpr auto k_max_off = (std::numeric_limits<OffsetT>::max)();
               if (start_off_val > k_max_off || end_off_val > k_max_off) [[unlikely]] {
                  if constexpr (WithFallback) {
                     clear();
                     return;
                  }
                  else {
                     assert(start_off_val <= k_max_off && end_off_val <= k_max_off);
                     clear();
                     return;
                  }
               }
            }
            start_off = static_cast<OffsetT>(start_off_val);
            end_off = static_cast<OffsetT>(end_off_val);
         }

         [[nodiscard]] bool try_jump(const char* base, const char* pos, const char*& out) noexcept
         {
            if (end_off == 0 || !base) [[unlikely]] {
               return false;
            }
            const char* const start = base + start_off;
            if (pos != start) [[unlikely]] {
               return false;
            }
            out = base + end_off;
            clear();
            return true;
         }
      };

      using lazy_streaming_extent_enabled = lazy_streaming_extent<std::size_t, false>;

      template <bool WithFallback>
      using lazy_streaming_extent_packed =
         std::conditional_t<lazy_streaming_packed_is_enabled, lazy_streaming_extent_enabled,
                            lazy_streaming_extent<std::uint32_t, WithFallback>>;

      template <auto Opts>
      struct lazy_streaming_slot_for
      {
         using type = lazy_streaming_extent_disabled;
      };

      template <auto Opts>
         requires(get_lazy_streaming_cursor_policy(Opts) == lazy_streaming_cursor_policy::enabled)
      struct lazy_streaming_slot_for<Opts>
      {
         using type = lazy_streaming_extent_enabled;
      };

      template <auto Opts>
         requires(get_lazy_streaming_cursor_policy(Opts) == lazy_streaming_cursor_policy::packed)
      struct lazy_streaming_slot_for<Opts>
      {
         using type = lazy_streaming_extent_packed<false>;
      };

      template <auto Opts>
         requires(get_lazy_streaming_cursor_policy(Opts) == lazy_streaming_cursor_policy::packed_with_fallback)
      struct lazy_streaming_slot_for<Opts>
      {
         using type = lazy_streaming_extent_packed<true>;
      };

      // Pure storage (no behavior) for lazy_json_view's per-value key + error — the key is
      // only meaningful while iterating an object, the error only tags views from fallible
      // lookups. The full layout holds both; the slim policy (lazy_slim_view) drops them
      // entirely: the key moves onto the iterator and error state is derived from a null
      // value pointer. The empty slim specialization occupies no space via
      // GLZ_NO_UNIQUE_ADDRESS. The view owns the accessor logic (key()/error()/has_error()),
      // so neither specialization needs stub getters/setters.
      template <bool Slim>
      struct lazy_view_meta
      {
         std::string_view key{};
         error_code error{error_code::none};
      };

      template <>
      struct lazy_view_meta<true>
      {};

      // Iterator-side key storage: empty under the full layout (the key lives on the stored
      // element view, GLZ_NO_UNIQUE_ADDRESS), a single string_view under the slim layout
      // (the value carries no key, so the iterator retains it).
      template <bool Slim>
      struct lazy_iter_key
      {};

      template <>
      struct lazy_iter_key<true>
      {
         std::string_view key{};
      };
   } // namespace detail

   template <auto Opts>
   using lazy_streaming_slot = typename detail::lazy_streaming_slot_for<Opts>::type;

   // ============================================================================
   // Window scans - structural scans of a buffer that holds a part of a JSON text, such
   // as the buffer of a streaming read. They never read at or past `end`, and reaching
   // it is not an error: the scan reports how far it got, so that the caller can refill
   // the buffer and scan again. An element or member counts as complete once the byte
   // after it is in the buffer (a number could otherwise continue past `end`).
   // ============================================================================

   // The complete elements of an array in [from, end): see count_complete_elements.
   struct window_elements
   {
      size_t count{}; // complete elements
      const char* first{}; // the first byte of the first of them, when there are any
      // Past the array's `]` when it is closed in the buffer; else the `,` before the first
      // element that is not complete in it, or `from` when none is. On an error, the byte
      // the error is at.
      const char* stop{};
      bool closed{}; // the array's `]` is in the buffer
      error_code ec{};
   };

   // Counts the elements of an array that are complete in [from, end), from `from` on:
   // the array's `[`, or the `,` after the elements already read. Elements are skipped,
   // not validated, except that one must start with a byte a value can start with.
   // A lazy_iterator constructed at `from` (with `end` and is_object false) iterates
   // these elements: it steps over the `[` or `,` it starts at.
   template <auto Opts>
   inline window_elements count_complete_elements(const char* from, const char* end) noexcept
   {
      window_elements run{.stop = from};
      auto skip_ws = [end](const char* p) noexcept {
         while (p < end && whitespace_table[uint8_t(*p)]) {
            ++p;
         }
         return p;
      };
      const char* p = skip_ws(from + 1);
      if (p < end && *p == ']' && *from == '[') {
         return {.stop = p + 1, .closed = true};
      }
      while (p < end) {
         const char* const first = p;
         p = detail::skip_value_lazy<Opts>(p, end, run.ec);
         if (bool(run.ec)) [[unlikely]] {
            run.stop = p;
            return run;
         }
         p = skip_ws(p);
         if (p >= end) {
            break;
         }
         if (run.count++ == 0) {
            run.first = first;
         }
         if (*p == ']') {
            run.stop = p + 1;
            run.closed = true;
            return run;
         }
         if (*p != ',') [[unlikely]] {
            run.stop = p;
            run.ec = error_code::expected_comma;
            return run;
         }
         run.stop = p;
         p = skip_ws(p + 1);
      }
      return run;
   }

   // ============================================================================
   // lazy_json_view - Truly lazy view with on-demand scanning
   // ============================================================================

   /**
    * @brief A truly lazy view into JSON data.
    *
    * No upfront processing - all navigation uses on-demand scanning.
    *
    * For objects, parse_pos_ tracks the current scan position to enable
    * efficient sequential key access (O(n) total instead of O(n²)).
    *
    * Memory layout (full: 48 bytes on 64-bit, 24 bytes on 32-bit):
    * - doc_: pointer to owning lazy_document (8/4 bytes). Optional: may be null for
    *   detached subviews constructed via lazy_json_view(nullptr, data) on null-terminated
    *   buffers. Views from lazy_json() always set doc_ to the owning document.
    *   The streaming cursor slot (consumed_) lives on lazy_document, so extent
    *   record/jump is skipped when doc_ is null.
    * - data_: pointer to value start in JSON (8/4 bytes)
    * - parse_pos_: current scan position for progressive parsing (8/4 bytes)
    * - meta_: key (16/8-byte string_view) + error_code + padding (see lazy_view_meta).
    *
    * Under the slim policy (lazy_slim_view = true on the opts) meta_ is empty and the
    * value shrinks to 24/12 bytes (the three pointers): the object key moves onto the
    * iterator and errors are signalled by a null data_. See lazy_slim_view_active.
    */
   template <auto Opts = opts{}>
   struct lazy_json_view
   {
     private:
      static constexpr bool slim_ = lazy_slim_view_active(Opts);

      const lazy_document<Opts>* doc_{};
      const char* data_{};
      mutable const char* parse_pos_{}; // Current scan position (advances on key access)

      // Key + error channel. Full (default) layout carries both on the value; under the
      // slim policy (lazy_slim_view) this is empty and the accessors below derive their
      // answers instead — see lazy_view_meta.
      GLZ_NO_UNIQUE_ADDRESS detail::lazy_view_meta<slim_> meta_{};

      lazy_json_view(error_code ec) noexcept
      {
         // Slim: an error view is simply one with a null data_ (the default), nothing to store.
         if constexpr (!slim_) {
            meta_.error = ec;
         }
      }

     public:
      lazy_json_view() = default;
      lazy_json_view(const lazy_document<Opts>* doc, const char* data) noexcept : doc_(doc), data_(data) {}

      [[nodiscard]] static lazy_json_view make_error(error_code ec) noexcept { return lazy_json_view{ec}; }

      [[nodiscard]] bool has_error() const noexcept
      {
         if constexpr (slim_) {
            return !data_;
         }
         else {
            return meta_.error != error_code::none;
         }
      }
      [[nodiscard]] error_code error() const noexcept
      {
         if constexpr (slim_) {
            return data_ ? error_code::none : error_code::unexpected_end;
         }
         else {
            return meta_.error;
         }
      }

      // Type checking - direct from JSON byte
      [[nodiscard]] bool is_null() const noexcept { return has_error() || !data_ || *data_ == 'n'; }
      [[nodiscard]] bool is_boolean() const noexcept
      {
         return !has_error() && data_ && (*data_ == 't' || *data_ == 'f');
      }
      [[nodiscard]] bool is_number() const noexcept
      {
         return !has_error() && data_ && (is_digit(uint8_t(*data_)) || *data_ == '-');
      }
      [[nodiscard]] bool is_string() const noexcept { return !has_error() && data_ && *data_ == '"'; }
      [[nodiscard]] bool is_array() const noexcept { return !has_error() && data_ && *data_ == '['; }
      [[nodiscard]] bool is_object() const noexcept { return !has_error() && data_ && *data_ == '{'; }

      explicit operator bool() const noexcept { return !has_error() && data_ && *data_ != 'n'; }

      [[nodiscard]] const char* data() const noexcept { return data_; }
      [[nodiscard]] const lazy_document<Opts>* document() const noexcept { return doc_; }
      [[nodiscard]] const char* json_end() const noexcept;

      // Progressive object-scan cursor accessors. Exposed so an external handle
      // can persist/restore the in-order field-scan position across reconstructed
      // views (keeps sequential key access O(n) total rather than O(n^2)).
      [[nodiscard]] const char* parse_pos() const noexcept { return parse_pos_; }
      void set_parse_pos(const char* p) const noexcept { parse_pos_ = p; }

      /// @brief Get the raw JSON bytes for this value
      /// @return string_view of the raw JSON, or empty if error
      /// @note Useful for passing to glz::read_json to deserialize into a struct
      /// @note Consider using read_into<T>() instead for better performance
      [[nodiscard]] std::string_view raw_json() const noexcept
      {
         if (has_error() || !data_) return {};
         const char* end = detail::skip_value_lazy<Opts>(data_, json_end());
         return {data_, static_cast<size_t>(end - data_)};
      }

      /// @brief Parse this value directly into a C++ type (single-pass, no double scanning)
      /// @tparam T The type to parse into
      /// @param value The object to populate
      /// @return Error context (check error_ctx.error for success/failure)
      /// @note This is more efficient than raw_json() + read_json() as it avoids scanning twice
      template <class T>
      [[nodiscard]] error_ctx read_into(T& value) const
      {
         if (has_error()) {
            return error_ctx{0, error()};
         }
         if (!data_) {
            return error_ctx{0, error_code::unexpected_end};
         }
         auto it = data_;
         if (const auto ec = detail::parse_lazy_value<Opts>(value, it, json_end()); bool(ec)) {
            return error_ctx{static_cast<size_t>(it - data_), ec};
         }
         // Streaming cursor: the value spans [data_, it). Record it so a
         // subsequent iterator advance over this element can jump instead of
         // re-scanning.
         if constexpr (lazy_streaming_cursor_active(Opts)) {
            // doc_ is null only for detached subviews; lazy_json()-backed views always have doc_.
            if (doc_) [[likely]] {
               doc_->consumed_.set(doc_->json_data(), data_, it);
            }
         }
         return {};
      }

      template <class T>
      [[nodiscard]] expected<T, error_ctx> get() const;

      [[nodiscard]] lazy_json_view operator[](size_t index) const;
      [[nodiscard]] lazy_json_view operator[](std::string_view key) const;
      [[nodiscard]] bool contains(std::string_view key) const;
      [[nodiscard]] size_t size() const;
      [[nodiscard]] bool empty() const noexcept;

      // Key access for object iteration. Under the slim policy the value does not carry
      // its key (returns {}); use the iterator's key() during traversal instead.
      [[nodiscard]] std::string_view key() const noexcept
      {
         if constexpr (slim_) {
            return {};
         }
         else {
            return meta_.key;
         }
      }

      [[nodiscard]] lazy_iterator<Opts> begin() const;
      [[nodiscard]] lazy_iterator<Opts> end() const;

      /// @brief Build an index for O(1) iteration and random access
      /// @return indexed_lazy_view with pre-computed element positions
      [[nodiscard]] indexed_lazy_view<Opts> index() const;

     private:
      friend struct lazy_document<Opts>;
      friend class lazy_iterator<Opts>;
      friend struct indexed_lazy_view<Opts>;
      friend class indexed_lazy_iterator<Opts>;

      // Constructor with key for iteration. Under the slim policy the key is not stored on
      // the value (it stays on the iterator).
      lazy_json_view(const lazy_document<Opts>* doc, const char* data, std::string_view key) noexcept
         : doc_(doc), data_(data)
      {
         if constexpr (!slim_) {
            meta_.key = key;
         }
      }

      // Skip whitespace helper
      // Note: The minified option is not used here because branch prediction
      // makes the whitespace loop essentially free when there's no whitespace.
      // Benchmarks show no benefit from skipping this check.
      static void skip_ws(const char*& p, [[maybe_unused]] const char* end) noexcept
      {
         if constexpr (Opts.null_terminated) {
            while (whitespace_table[uint8_t(*p)]) ++p;
         }
         else {
            while (p < end && whitespace_table[uint8_t(*p)]) ++p;
         }
      }

      // Parse a key from current position, return key and advance p
      static std::string_view parse_key(const char*& p, const char* end) noexcept;
   };

   // ============================================================================
   // lazy_document - Minimal container, no upfront processing
   // ============================================================================

   template <auto Opts = opts{}>
   struct lazy_document
   {
     private:
      const char* json_{};
      size_t len_{};
      const char* root_data_{};
      mutable lazy_json_view<Opts> root_view_{}; // Cached root view with parse_pos_

      // Opt-in streaming cursor (see lazy_streaming_cursor_policy). Default off → empty disabled type.
      GLZ_NO_UNIQUE_ADDRESS mutable lazy_streaming_slot<Opts> consumed_{};

      friend struct lazy_json_view<Opts>;
      friend class lazy_iterator<Opts>;

      // Factory method for lazy_json
      template <auto O, class Buffer>
      friend expected<lazy_document<O>, error_ctx> lazy_json(Buffer&&);

      // Helper to initialize root_view_ with correct doc_ pointer
      void init_root_view() noexcept { root_view_ = lazy_json_view<Opts>{this, root_data_}; }

     public:
      lazy_document() = default;

      // Copy constructor - fix doc_ pointer and preserve parse_pos_
      lazy_document(const lazy_document& other)
         : json_(other.json_), len_(other.len_), root_data_(other.root_data_), consumed_(other.consumed_)
      {
         init_root_view();
         root_view_.parse_pos_ = other.root_view_.parse_pos_;
      }

      lazy_document& operator=(const lazy_document& other)
      {
         if (this != &other) {
            json_ = other.json_;
            len_ = other.len_;
            root_data_ = other.root_data_;
            consumed_ = other.consumed_;
            init_root_view();
            root_view_.parse_pos_ = other.root_view_.parse_pos_;
         }
         return *this;
      }

      // Move constructor - fix doc_ pointer and transfer parse_pos_
      lazy_document(lazy_document&& other) noexcept
         : json_(other.json_), len_(other.len_), root_data_(other.root_data_), consumed_(other.consumed_)
      {
         init_root_view();
         root_view_.parse_pos_ = other.root_view_.parse_pos_;
      }

      lazy_document& operator=(lazy_document&& other) noexcept
      {
         if (this != &other) {
            json_ = other.json_;
            len_ = other.len_;
            root_data_ = other.root_data_;
            consumed_ = other.consumed_;
            init_root_view();
            root_view_.parse_pos_ = other.root_view_.parse_pos_;
         }
         return *this;
      }

      /// @brief Get the root view (cached, enables progressive key scanning)
      [[nodiscard]] lazy_json_view<Opts>& root() noexcept { return root_view_; }

      [[nodiscard]] const lazy_json_view<Opts>& root() const noexcept { return root_view_; }

      [[nodiscard]] lazy_json_view<Opts> operator[](std::string_view key) const { return root_view_[key]; }
      [[nodiscard]] lazy_json_view<Opts> operator[](size_t index) const { return root_view_[index]; }

      [[nodiscard]] bool is_null() const noexcept { return !root_data_ || *root_data_ == 'n'; }
      [[nodiscard]] bool is_array() const noexcept { return root_data_ && *root_data_ == '['; }
      [[nodiscard]] bool is_object() const noexcept { return root_data_ && *root_data_ == '{'; }

      explicit operator bool() const noexcept { return !is_null(); }

      [[nodiscard]] const char* json_data() const noexcept { return json_; }
      [[nodiscard]] size_t json_size() const noexcept { return len_; }

      /// @brief Reset parse position to beginning (for re-scanning from start)
      void reset_parse_pos() noexcept { root_view_.parse_pos_ = nullptr; }
   };

   // ============================================================================
   // lazy_iterator - Forward iterator with lazy scanning
   // ============================================================================

   template <auto Opts>
   class lazy_iterator
   {
     private:
      const lazy_document<Opts>* doc_{};
      const char* json_end_{};
      const char* container_start_{}; // '[' / '{' of the container being iterated
      char close_char_{};
      bool is_object_{};
      bool at_end_{true};
      lazy_json_view<Opts> current_view_{}; // Stored view for parse_pos_ optimization

      // Slim policy only: the value no longer carries its key, so the iterator retains
      // the current element's key here. Empty (zero-size) under the full layout.
      GLZ_NO_UNIQUE_ADDRESS detail::lazy_iter_key<lazy_slim_view_active(Opts)> iter_key_{};

     public:
      using iterator_category = std::forward_iterator_tag;
      using value_type = lazy_json_view<Opts>;
      using difference_type = std::ptrdiff_t;
      using pointer = void;
      using reference = lazy_json_view<Opts>&;

      lazy_iterator() = default;

      lazy_iterator(const lazy_document<Opts>* doc, const char* container_start, const char* end, bool is_object);

      // Return reference to stored view - allows parse_pos_ optimization when user uses auto&
      reference operator*() { return current_view_; }
      const lazy_json_view<Opts>& operator*() const { return current_view_; }

      // Current element's object key (empty for arrays). Works under both value layouts:
      // the full layout reads it back from the stored view, the slim layout from iter_key_.
      [[nodiscard]] std::string_view key() const noexcept
      {
         if constexpr (lazy_slim_view_active(Opts)) {
            return iter_key_.key;
         }
         else {
            return current_view_.key();
         }
      }

      lazy_iterator& operator++();

      /// @brief The value of `it++`: the step, which waits for what the expression does with the element
      ///
      /// `(*it++).get<T>()` is read_next<T>(), and `(*it++).read_into(value)` does the same for a
      /// value that exists. A conversion to a view of the element or to an iterator makes the step
      /// as well: `lazy_iterator<Opts> before = it++;`. Without any of these the iterator is
      /// incremented where the step's life ends: at the end of the expression, or, for
      /// `auto step = it++;`, of that variable's scope, which the iterator has to outlive. The
      /// step is made once: a second read is unexpected_end.
      class post_increment
      {
         lazy_iterator* it_;

         GLZ_ALWAYS_INLINE lazy_iterator* take() noexcept { return std::exchange(it_, nullptr); }

        public:
         explicit post_increment(lazy_iterator& it) noexcept : it_(&it) {}
         post_increment(const post_increment&) = delete;
         post_increment& operator=(const post_increment&) = delete;
         // Inlined, so that nothing is left of the step where a read has made it.
         GLZ_ALWAYS_INLINE ~post_increment()
         {
            if (it_) [[unlikely]] {
               ++*it_;
            }
         }

         // The step itself, which cannot be copied: neither `auto element = *it++;` nor a function
         // that returns `*it++` compiles.
         [[nodiscard]] post_increment&& operator*() && noexcept GLZ_LIFETIMEBOUND { return std::move(*this); }

         template <class T>
         [[nodiscard]] GLZ_ALWAYS_INLINE expected<T, error_ctx> get() &&
         {
            if (auto* const it = take()) [[likely]] {
               return it->template read_next<T>();
            }
            return unexpected(error_ctx{0, error_code::unexpected_end});
         }
         template <class T>
         [[nodiscard]] GLZ_ALWAYS_INLINE error_ctx read_into(T& value) &&
         {
            if (auto* const it = take()) [[likely]] {
               return it->read_and_step(value);
            }
            return error_ctx{0, error_code::unexpected_end};
         }

         operator lazy_json_view<Opts>() && { return lazy_iterator(std::move(*this)).current_view_; }
         operator lazy_iterator() &&
         {
            auto* const it = take();
            if (!it) [[unlikely]] {
               return {};
            }
            const auto before = *it;
            ++*it;
            return before;
         }
      };

      post_increment operator++(int) noexcept GLZ_LIFETIMEBOUND { return post_increment{*this}; }

      /// @brief Read the current element and step to the next one, in one pass
      ///
      /// The element is parsed and the step continues where the parse ended. Unlike
      /// `it->read_into(value); ++it;` nothing is recorded in the document in between, and
      /// malformed text is an error: see next(). At the end of the container the result is
      /// unexpected_end.
      /// @return the element, or the error of the parse or of the step after it; the error's
      ///         position counts from the start of the element
      template <class T>
      [[nodiscard]] GLZ_ALWAYS_INLINE expected<T, error_ctx> read_next()
      {
         T value{};
         if (const auto ec = read_and_step(value)) [[unlikely]] {
            return unexpected(ec);
         }
         return value;
      }

      /// @brief Step to the next element as operator++ does, and report what operator++ passes over
      ///
      /// An error is: a step from the end (unexpected_end), an element that no value starts
      /// with or a literal that is misspelled (syntax_error), an element that neither a comma nor
      /// the container's end follows (expected_comma), a comma before the container's end
      /// (syntax_error), a container that ends with the text (unexpected_end), and a next member
      /// without a key (expected_quote) or a colon (expected_colon). Not checked are the first
      /// member's key and colon, and what an element that is stepped over holds. The iterator
      /// is at the end after an error.
      [[nodiscard]] error_ctx next();

      bool operator==(const lazy_iterator& other) const { return at_end_ == other.at_end_; }

     private:
      template <class T>
      error_ctx read_and_step(T& value);
      // At the end the view has no data, so that a read of it is an error and not the last element again.
      void set_at_end() noexcept
      {
         at_end_ = true;
         current_view_ = lazy_json_view<Opts>{doc_, nullptr};
         if constexpr (lazy_slim_view_active(Opts)) {
            iter_key_.key = {};
         }
         else {
            current_view_.meta_.error = error_code::unexpected_end;
         }
      }
      // The error is a member without a key or a colon; the iterator is at the member all the same.
      error_code advance_to_next_element(const char*& pos);
      const char* current_element_end();
      error_code step_from(const char*& pos);
      error_code step_or_finish(const char*& pos);
      void finish_at(const char* close);
      void skip_ws(const char*& p) noexcept
      {
         if constexpr (Opts.null_terminated) {
            while (whitespace_table[uint8_t(*p)]) ++p;
         }
         else {
            while (p < json_end_ && whitespace_table[uint8_t(*p)]) ++p;
         }
      }
   };

   // ============================================================================
   // indexed_lazy_view - Lazy view with pre-built element index for O(1) access
   // ============================================================================

   /**
    * @brief A lazy view with a pre-built index for O(1) iteration and random access.
    *
    * Created by calling `index()` on a lazy_json_view. Scans the container once
    * to build an index of element positions, then provides:
    * - O(1) iteration advancement (vs O(element_size) for lazy_json_view)
    * - O(1) random access by index
    * - O(1) size query
    *
    * Elements returned are still lazy_json_view objects, so nested access remains lazy.
    *
    * Memory: Base view + 8 bytes per element (+ 16 bytes per element for objects with keys)
    */
   template <auto Opts>
   struct indexed_lazy_view
   {
     private:
      const lazy_document<Opts>* doc_{};
      const char* json_end_{};
      std::vector<const char*> value_starts_;
      std::vector<std::string_view> keys_; // Only populated for objects
      bool is_object_{};

      friend class indexed_lazy_iterator<Opts>;

     public:
      indexed_lazy_view() = default;

      /// @brief Number of elements - O(1)
      [[nodiscard]] size_t size() const noexcept { return value_starts_.size(); }

      /// @brief Check if empty - O(1)
      [[nodiscard]] bool empty() const noexcept { return value_starts_.empty(); }

      /// @brief Check if this is an indexed object
      [[nodiscard]] bool is_object() const noexcept { return is_object_; }

      /// @brief Check if this is an indexed array
      [[nodiscard]] bool is_array() const noexcept { return !is_object_; }

      /// @brief O(1) random access by index
      [[nodiscard]] lazy_json_view<Opts> operator[](size_t index) const
      {
         if (index >= value_starts_.size()) {
            return lazy_json_view<Opts>::make_error(error_code::exceeded_static_array_size);
         }
         std::string_view key = is_object_ ? keys_[index] : std::string_view{};
         return lazy_json_view<Opts>{doc_, value_starts_[index], key};
      }

      /// @brief O(n) key lookup for objects (linear search in index)
      [[nodiscard]] lazy_json_view<Opts> operator[](std::string_view key) const
      {
         if (!is_object_) {
            return lazy_json_view<Opts>::make_error(error_code::get_wrong_type);
         }
         for (size_t i = 0; i < keys_.size(); ++i) {
            if (keys_[i] == key) {
               return lazy_json_view<Opts>{doc_, value_starts_[i], keys_[i]};
            }
         }
         return lazy_json_view<Opts>::make_error(error_code::key_not_found);
      }

      /// @brief Check if object contains key - O(n) linear search
      [[nodiscard]] bool contains(std::string_view key) const
      {
         if (!is_object_) return false;
         for (const auto& k : keys_) {
            if (k == key) return true;
         }
         return false;
      }

      [[nodiscard]] indexed_lazy_iterator<Opts> begin() const;
      [[nodiscard]] indexed_lazy_iterator<Opts> end() const;

     private:
      friend struct lazy_json_view<Opts>;

      // Private constructor used by lazy_json_view::index()
      indexed_lazy_view(const lazy_document<Opts>* doc, const char* json_end, bool is_object)
         : doc_(doc), json_end_(json_end), is_object_(is_object)
      {}

      void reserve(size_t n)
      {
         value_starts_.reserve(n);
         if (is_object_) {
            keys_.reserve(n);
         }
      }

      void add_element(const char* value_start, std::string_view key = {})
      {
         value_starts_.push_back(value_start);
         if (is_object_) {
            keys_.push_back(key);
         }
      }
   };

   // ============================================================================
   // indexed_lazy_iterator - O(1) advancement using pre-built index
   // ============================================================================

   template <auto Opts>
   class indexed_lazy_iterator
   {
     private:
      const indexed_lazy_view<Opts>* parent_{};
      size_t index_{};
      mutable lazy_json_view<Opts> current_view_{}; // Cached for reference return

     public:
      using iterator_category = std::random_access_iterator_tag;
      using value_type = lazy_json_view<Opts>;
      using difference_type = std::ptrdiff_t;
      using pointer = void;
      using reference = lazy_json_view<Opts>&;

      indexed_lazy_iterator() = default;
      indexed_lazy_iterator(const indexed_lazy_view<Opts>* parent, size_t index) : parent_(parent), index_(index) {}

      reference operator*() const
      {
         std::string_view key = parent_->is_object_ ? parent_->keys_[index_] : std::string_view{};
         current_view_ = lazy_json_view<Opts>{parent_->doc_, parent_->value_starts_[index_], key};
         return current_view_;
      }

      lazy_json_view<Opts>* operator->() const
      {
         operator*(); // Update current_view_
         return &current_view_;
      }

      // Current element's object key (empty for arrays). Read from the parent's key
      // index, so it works under both value layouts (slim value carries no key).
      [[nodiscard]] std::string_view key() const noexcept
      {
         return parent_->is_object_ ? parent_->keys_[index_] : std::string_view{};
      }

      indexed_lazy_iterator& operator++()
      {
         ++index_;
         return *this;
      }

      indexed_lazy_iterator operator++(int)
      {
         auto tmp = *this;
         ++index_;
         return tmp;
      }

      indexed_lazy_iterator& operator--()
      {
         --index_;
         return *this;
      }

      indexed_lazy_iterator operator--(int)
      {
         auto tmp = *this;
         --index_;
         return tmp;
      }

      indexed_lazy_iterator& operator+=(difference_type n)
      {
         index_ = static_cast<size_t>(static_cast<difference_type>(index_) + n);
         return *this;
      }

      indexed_lazy_iterator& operator-=(difference_type n)
      {
         index_ = static_cast<size_t>(static_cast<difference_type>(index_) - n);
         return *this;
      }

      indexed_lazy_iterator operator+(difference_type n) const
      {
         return {parent_, static_cast<size_t>(static_cast<difference_type>(index_) + n)};
      }

      indexed_lazy_iterator operator-(difference_type n) const
      {
         return {parent_, static_cast<size_t>(static_cast<difference_type>(index_) - n)};
      }

      difference_type operator-(const indexed_lazy_iterator& other) const
      {
         return static_cast<difference_type>(index_) - static_cast<difference_type>(other.index_);
      }

      reference operator[](difference_type n) const
      {
         std::string_view key =
            parent_->is_object_ ? parent_->keys_[index_ + static_cast<size_t>(n)] : std::string_view{};
         current_view_ =
            lazy_json_view<Opts>{parent_->doc_, parent_->value_starts_[index_ + static_cast<size_t>(n)], key};
         return current_view_;
      }

      bool operator==(const indexed_lazy_iterator& other) const { return index_ == other.index_; }
      bool operator!=(const indexed_lazy_iterator& other) const { return index_ != other.index_; }
      bool operator<(const indexed_lazy_iterator& other) const { return index_ < other.index_; }
      bool operator<=(const indexed_lazy_iterator& other) const { return index_ <= other.index_; }
      bool operator>(const indexed_lazy_iterator& other) const { return index_ > other.index_; }
      bool operator>=(const indexed_lazy_iterator& other) const { return index_ >= other.index_; }

      friend indexed_lazy_iterator operator+(difference_type n, const indexed_lazy_iterator& it) { return it + n; }
   };

   // ============================================================================
   // Implementation: lazy_json_view methods (truly lazy - no structural index)
   // ============================================================================

   template <auto Opts>
   inline const char* lazy_json_view<Opts>::json_end() const noexcept
   {
      return doc_ ? doc_->json_ + doc_->len_ : nullptr;
   }

   template <auto Opts>
   inline std::string_view lazy_json_view<Opts>::parse_key(const char*& p, const char* end) noexcept
   {
      // A non-null-terminated buffer has no '\0' sentinel, so a scan loop can reach the next
      // key position with p == end (e.g. after a trailing comma). Guard the opening dereference.
      if constexpr (!Opts.null_terminated) {
         if (p >= end) return {};
      }
      if (*p != '"') return {};
      const char* const start = p;
      ++p; // skip opening quote
      const char* key_start = p;

      while (p < end) {
         const char* quote = static_cast<const char*>(std::memchr(p, '"', static_cast<size_t>(end - p)));
         if (!quote) [[unlikely]] {
            p = end;
            return std::string_view{key_start, static_cast<size_t>(end - key_start)};
         }

         // Count preceding backslashes to check if escaped
         size_t backslashes = 0;
         const char* check = quote - 1;
         while (check > start && *check == '\\') {
            ++backslashes;
            --check;
         }

         if ((backslashes & 1) == 0) {
            // Even backslashes = real quote
            std::string_view key{key_start, static_cast<size_t>(quote - key_start)};
            p = quote + 1; // skip closing quote
            return key;
         }
         // Odd backslashes = escaped quote, continue searching
         p = quote + 1;
      }
      return std::string_view{key_start, static_cast<size_t>(p - key_start)};
   }

   template <auto Opts>
   inline lazy_json_view<Opts> lazy_json_view<Opts>::operator[](size_t index) const
   {
      if (has_error()) return *this;
      if (!is_array()) return make_error(error_code::get_wrong_type);

      const char* end = json_end();
      const char* p = data_ + 1; // skip '['
      skip_ws(p, end);

      // Check for empty array. json_end_ bounds the message in both modes: null_terminated does
      // not guarantee the '\0' sits at json_end_, so fall back to the bound here too.
      if (p >= end || *p == ']') return make_error(error_code::exceeded_static_array_size);

      // Skip 'index' elements using lazy scanning
      for (size_t i = 0; i < index; ++i) {
         p = detail::skip_value_lazy<Opts>(p, end);
         skip_ws(p, end);

         if (p >= end || *p == ']') return make_error(error_code::exceeded_static_array_size);

         if (*p == ',') {
            ++p;
            skip_ws(p, end);
         }
      }

      // The requested index landed at or past end-of-input (a trailing comma with no following
      // element, or an unclosed array); a view positioned at end would read past the buffer, or,
      // when null_terminated, off the message into trailing bytes.
      if (p >= end) return make_error(error_code::exceeded_static_array_size);
      return {doc_, p};
   }

   template <auto Opts>
   inline lazy_json_view<Opts> lazy_json_view<Opts>::operator[](std::string_view key) const
   {
      if (has_error()) return *this;
      if (!is_object()) return make_error(error_code::get_wrong_type);

      const char* end = json_end();
      const char* obj_start = data_ + 1; // skip '{'

      // Determine search start position
      // parse_pos_ points to the VALUE of the last found key (lazy skip)
      // We need to skip past it before continuing the search
      const char* search_start = obj_start;
      if (parse_pos_ && parse_pos_ > data_) {
         // Lazily skip past the last found value now
         const char* p = parse_pos_;
         p = detail::skip_value_lazy<Opts>(p, end);
         skip_ws(p, end);
         if (p < end && *p == ',') {
            ++p;
            skip_ws(p, end);
         }
         search_start = p;
      }

      const char* p = search_start;
      skip_ws(p, end);

      // Forward pass: search from current position to end of object
      while (true) {
         // Check for end of object. json_end_ bounds the message in both modes (null_terminated
         // does not guarantee the '\0' sits at json_end_); this is also the loop's backstop
         // against an unclosed object spinning forever on a key parse that never advances.
         if (p >= end || *p == '}') break;

         // Parse key
         auto k = parse_key(p, end);
         skip_ws(p, end);

         // Skip ':'
         if (p < end && *p == ':') {
            ++p;
            skip_ws(p, end);
         }

         // Check if key matches
         if (k == key) {
            // A matched key whose value begins at or past json_end_ is truncated; a view
            // positioned at end would read past the buffer (or, when null_terminated, off the
            // message into trailing bytes). Return the error before storing parse_pos_ so a
            // truncated match leaves no state.
            if (p >= end) return make_error(error_code::unexpected_end);
            parse_pos_ = p; // Store value position (lazy - don't skip yet)
            return {doc_, p};
         }

         // Skip value using lazy scanning
         p = detail::skip_value_lazy<Opts>(p, end);
         skip_ws(p, end);

         // Skip comma
         if (p < end && *p == ',') {
            ++p;
            skip_ws(p, end);
         }
      }

      // Wrap-around pass: search from beginning to where we started
      if (search_start != obj_start) {
         p = obj_start;
         skip_ws(p, end);

         while (p < search_start) {
            // Check for end of object (see forward pass).
            if (p >= end || *p == '}') break;

            // Parse key
            auto k = parse_key(p, end);
            skip_ws(p, end);

            // Skip ':'
            if (p < end && *p == ':') {
               ++p;
               skip_ws(p, end);
            }

            // Check if key matches
            if (k == key) {
               // A matched key whose value begins at or past json_end_ is truncated; a view
               // positioned at end would read past the buffer (or, when null_terminated, off the
               // message into trailing bytes). Return the error before storing parse_pos_ so a
               // truncated match leaves no state.
               if (p >= end) return make_error(error_code::unexpected_end);
               parse_pos_ = p; // Store value position (lazy - don't skip yet)
               return {doc_, p};
            }

            // Skip value using lazy scanning
            p = detail::skip_value_lazy<Opts>(p, end);
            skip_ws(p, end);

            // Skip comma
            if (p < end && *p == ',') {
               ++p;
               skip_ws(p, end);
            }
         }
      }

      return make_error(error_code::key_not_found);
   }

   template <auto Opts>
   inline bool lazy_json_view<Opts>::contains(std::string_view key) const
   {
      auto result = (*this)[key];
      return !result.has_error();
   }

   template <auto Opts>
   inline size_t lazy_json_view<Opts>::size() const
   {
      if (has_error() || !data_) return 0;
      if (!is_array() && !is_object()) return 0;

      const char* end = json_end();
      const char* p = data_ + 1;
      skip_ws(p, end);

      const char close_char = is_array() ? ']' : '}';

      // json_end_ bounds the message in both modes: null_terminated does not guarantee the '\0'
      // sits at json_end_, so fall back to the bound here and throughout the loop below.
      if (p >= end || *p == close_char) return 0;

      size_t count = 0;
      const bool is_obj = is_object();

      while (true) {
         // Stop before scanning a key/value at or past end. This keeps skip_string_fast and
         // skip_value_lazy from dereferencing off the buffer, and is the loop's backstop against
         // an unclosed container running off the end.
         if (p >= end) return count;

         if (is_obj) {
            // Skip key
            p = detail::skip_string_fast<Opts>(p, end);
            skip_ws(p, end);
            if (p < end && *p == ':') {
               ++p;
               skip_ws(p, end);
            }
            // The value begins at or past end (truncated pair); don't count it, so size() agrees
            // with index() and iteration.
            if (p >= end) return count;
         }

         // Skip value
         p = detail::skip_value_lazy<Opts>(p, end);
         ++count;
         skip_ws(p, end);

         if (p >= end || *p == close_char) return count;

         if (*p == ',') {
            ++p;
            skip_ws(p, end);
         }
      }
   }

   template <auto Opts>
   inline bool lazy_json_view<Opts>::empty() const noexcept
   {
      if (has_error() || !data_) return true;
      if (is_null()) return true;
      if (!is_array() && !is_object()) return false;

      const char* end = json_end();
      const char* p = data_ + 1;
      skip_ws(p, end);

      const char close_char = is_array() ? ']' : '}';
      // json_end_ bounds the message in both modes (null_terminated does not guarantee the '\0'
      // sits at json_end_); a container with nothing before end is empty. This keeps empty()
      // consistent with size()/index()/iteration reporting 0 on a bare, unclosed container.
      return p >= end || *p == close_char;
   }

   // ============================================================================
   // lazy_iterator implementation (truly lazy)
   // ============================================================================

   template <auto Opts>
   inline lazy_iterator<Opts>::lazy_iterator(const lazy_document<Opts>* doc, const char* container_start,
                                             const char* end, bool is_object)
      : doc_(doc), json_end_(end), container_start_(container_start), is_object_(is_object), at_end_(false)
   {
      close_char_ = is_object ? '}' : ']';
      const char* pos = container_start + 1; // skip '[' or '{'
      skip_ws(pos);

      // Check for empty container
      if (pos >= json_end_ || *pos == close_char_) {
         finish_at(pos);
         return;
      }

      // Position at first element and initialize current_view_
      advance_to_next_element(pos);
   }

   template <auto Opts>
   inline error_code lazy_iterator<Opts>::advance_to_next_element(const char*& pos)
   {
      auto ec = error_code::none;
      std::string_view key{};
      if (is_object_) {
         // Parse key
         if (pos < json_end_ && *pos != '"') [[unlikely]] {
            ec = error_code::expected_quote;
         }
         key = lazy_json_view<Opts>::parse_key(pos, json_end_);
         skip_ws(pos);

         // Skip ':'
         if (pos < json_end_ && *pos == ':') {
            ++pos;
            skip_ws(pos);
         }
         else if (!bool(ec)) [[unlikely]] {
            ec = error_code::expected_colon;
         }
      }
      // A value that begins at or past json_end_ is a truncated element; stop iterating instead
      // of handing back a view whose data pointer sits at end (every view op reads *data_, an
      // out-of-bounds read for a non-null-terminated buffer). This bound is unconditional on
      // purpose: json_end_ is the authoritative end of the message, whereas null_terminated only
      // promises a '\0' sentinel exists, not that it sits at json_end_ (it may be trailing buffer
      // content further on), so '\0' cannot substitute here. It is also the iterator's only
      // backstop against spinning forever on unclosed null-terminated input.
      if (pos >= json_end_) {
         set_at_end();
         return error_code::unexpected_end;
      }
      // Full layout stores the key on the view; slim layout keeps it on the iterator.
      current_view_ = lazy_json_view<Opts>{doc_, pos, key};
      if constexpr (lazy_slim_view_active(Opts)) {
         iter_key_.key = key;
      }
      return ec;
   }

   // The end of the current element: the extent that a read recorded, or a skip over the value.
   template <auto Opts>
   inline const char* lazy_iterator<Opts>::current_element_end()
   {
      const char* pos = current_view_.data();

      if constexpr (lazy_streaming_cursor_active(Opts)) {
         if (doc_) [[likely]] {
            if (doc_->consumed_.try_jump(doc_->json_data(), pos, pos)) {
               return pos;
            }
         }
      }
      // Optimization: if user accessed fields via operator[], parse_pos_ tells us how far we scanned
      // We can skip from there instead of re-scanning the entire element
      // Note: check current_view_.is_object(), not is_object_ (which is about the container)
      if (current_view_.is_object() && current_view_.parse_pos_ && current_view_.parse_pos_ > pos) {
         // Skip the last accessed value, then scan to end of object
         pos = current_view_.parse_pos_;
         pos = detail::skip_value_lazy<Opts>(pos, json_end_);
         // Skip remaining content until we close this object (depth 1 -> 0)
         return detail::skip_to_depth_zero<Opts>(pos, json_end_, 1);
      }
      // No optimization possible, skip entire value
      return detail::skip_value_lazy<Opts>(pos, json_end_);
   }

   // Ends the iteration at the container's closing byte, and records the container's full
   // extent so a parent iterator advancing over us can jump (self-composing streaming cursor).
   template <auto Opts>
   inline void lazy_iterator<Opts>::finish_at(const char* close)
   {
      set_at_end();
      if constexpr (lazy_streaming_cursor_active(Opts)) {
         if (doc_) [[likely]] {
            doc_->consumed_.set(doc_->json_data(), container_start_, (close < json_end_) ? close + 1 : close);
         }
      }
   }

   template <auto Opts>
   inline lazy_iterator<Opts>& lazy_iterator<Opts>::operator++()
   {
      if (at_end_) return *this;

      const char* pos = current_element_end();
      skip_ws(pos);

      if (pos >= json_end_ || *pos == close_char_) {
         finish_at(pos);
         return *this;
      }

      // Skip comma
      if (*pos == ',') {
         ++pos;
         skip_ws(pos);
      }

      // Advance to next element (updates current_view_)
      advance_to_next_element(pos);

      return *this;
   }

   // The checked step from `pos`, the end of the current element. `pos` goes to the next element,
   // or to where the error is.
   template <auto Opts>
   GLZ_ALWAYS_INLINE error_code lazy_iterator<Opts>::step_from(const char*& pos)
   {
      skip_ws(pos);
      // From one element of an array to another only the position changes.
      if (!is_object_ && pos < json_end_ && *pos == ',') [[likely]] {
         const char* next = pos + 1;
         skip_ws(next);
         if (next < json_end_ && *next != ']') [[likely]] {
            pos = next;
            current_view_.data_ = next;
            current_view_.parse_pos_ = nullptr;
            return error_code::none;
         }
      }
      return step_or_finish(pos);
   }

   // step_from for a member of an object, the end of the container, and every error.
   template <auto Opts>
   inline error_code lazy_iterator<Opts>::step_or_finish(const char*& pos)
   {
      if (pos < json_end_ && *pos == close_char_) {
         finish_at(pos);
         return error_code::none;
      }
      auto ec = error_code::none;
      if (pos >= json_end_) {
         ec = error_code::unexpected_end;
      }
      else if (*pos != ',') {
         ec = error_code::expected_comma;
      }
      else {
         ++pos;
         skip_ws(pos);
         ec = (pos < json_end_ && *pos == close_char_) ? error_code::syntax_error : advance_to_next_element(pos);
      }
      if (bool(ec)) {
         set_at_end();
      }
      return ec;
   }

   template <auto Opts>
   template <class T>
   GLZ_ALWAYS_INLINE error_ctx lazy_iterator<Opts>::read_and_step(T& value)
   {
      if (at_end_) [[unlikely]] {
         return error_ctx{0, error_code::unexpected_end};
      }
      const char* const element = current_view_.data();
      const char* pos = element;
      auto ec = detail::parse_lazy_value<Opts>(value, pos, json_end_);
      if (bool(ec)) [[unlikely]] {
         set_at_end();
      }
      else {
         ec = step_from(pos);
      }
      if (bool(ec)) [[unlikely]] {
         return error_ctx{static_cast<size_t>(pos - element), ec};
      }
      return {};
   }

   template <auto Opts>
   inline error_ctx lazy_iterator<Opts>::next()
   {
      if (at_end_) [[unlikely]] {
         return error_ctx{0, error_code::unexpected_end};
      }
      if (const auto ec = detail::check_value_start(current_view_.data(), json_end_); bool(ec)) [[unlikely]] {
         set_at_end();
         return error_ctx{0, ec};
      }
      const char* const element = current_view_.data();
      const char* pos = current_element_end();
      if (const auto ec = step_from(pos); bool(ec)) [[unlikely]] {
         return error_ctx{static_cast<size_t>(pos - element), ec};
      }
      return {};
   }

   template <auto Opts>
   inline lazy_iterator<Opts> lazy_json_view<Opts>::begin() const
   {
      if (has_error() || !data_) return end();
      if (!is_array() && !is_object()) return end();
      return lazy_iterator<Opts>{doc_, data_, json_end(), is_object()};
   }

   template <auto Opts>
   inline lazy_iterator<Opts> lazy_json_view<Opts>::end() const
   {
      return lazy_iterator<Opts>{};
   }

   // ============================================================================
   // indexed_lazy_view implementation
   // ============================================================================

   template <auto Opts>
   inline indexed_lazy_iterator<Opts> indexed_lazy_view<Opts>::begin() const
   {
      return indexed_lazy_iterator<Opts>{this, 0};
   }

   template <auto Opts>
   inline indexed_lazy_iterator<Opts> indexed_lazy_view<Opts>::end() const
   {
      return indexed_lazy_iterator<Opts>{this, value_starts_.size()};
   }

   // ============================================================================
   // lazy_json_view::index() implementation
   // ============================================================================

   template <auto Opts>
   inline indexed_lazy_view<Opts> lazy_json_view<Opts>::index() const
   {
      // Return empty indexed view for non-containers or errors
      if (has_error() || !data_ || (!is_array() && !is_object())) {
         return indexed_lazy_view<Opts>{};
      }

      const char* end = json_end();
      indexed_lazy_view<Opts> result{doc_, end, is_object()};

      const char* p = data_ + 1; // skip '[' or '{'
      skip_ws(p, end);

      const char close_char = is_array() ? ']' : '}';
      const bool is_obj = is_object();

      // Check for empty container. json_end_ bounds the message in both modes: null_terminated
      // does not guarantee the '\0' sits at json_end_, so fall back to the bound throughout.
      if (p >= end || *p == close_char) return result;

      // Scan and record all element positions
      while (true) {
         // Stop before parsing a key/value at or past end: this keeps the scans from reading off
         // the buffer and is the loop's backstop against an unclosed container looping forever
         // (repeatedly recording an element positioned at end).
         if (p >= end) break;

         std::string_view key{};
         if (is_obj) {
            // Parse and record key
            key = parse_key(p, end);
            skip_ws(p, end);

            // Skip ':'
            if (p < end && *p == ':') {
               ++p;
               skip_ws(p, end);
            }
         }

         // A truncated element whose value begins at or past json_end_ must not be recorded:
         // an indexed view would later hand back a view positioned at end.
         if (p >= end) break;

         // Record element start position
         result.add_element(p, key);

         // Skip value
         p = detail::skip_value_lazy<Opts>(p, end);
         skip_ws(p, end);

         // Check for end of container
         if (p >= end || *p == close_char) break;

         // Skip comma
         if (*p == ',') {
            ++p;
            skip_ws(p, end);
         }
      }

      return result;
   }

   // ============================================================================
   // lazy_json_view::get<T>() implementation
   // ============================================================================

   template <auto Opts>
   template <class T>
   [[nodiscard]] inline expected<T, error_ctx> lazy_json_view<Opts>::get() const
   {
      if (has_error()) {
         return unexpected(error_ctx{0, error()});
      }

      const char* end = json_end();

      if constexpr (std::is_same_v<T, bool>) {
         if (!is_boolean()) {
            return unexpected(error_ctx{0, error_code::get_wrong_type});
         }
         return *data_ == 't';
      }
      else if constexpr (std::is_same_v<T, std::nullptr_t>) {
         if (!is_null()) {
            return unexpected(error_ctx{0, error_code::get_wrong_type});
         }
         return nullptr;
      }
      else if constexpr (std::is_same_v<T, std::string>) {
         if (!is_string()) {
            return unexpected(error_ctx{0, error_code::get_wrong_type});
         }
         auto it = data_;
         context ctx{};
         skip_value<JSON>::op<opts{}>(ctx, it, end);
         if (bool(ctx.error)) {
            return unexpected(error_ctx{0, ctx.error});
         }
         std::string_view raw{data_, static_cast<size_t>(it - data_)};
         return glz::read_json<std::string>(raw);
      }
      else if constexpr (std::is_same_v<T, std::string_view>) {
         if (!is_string()) {
            return unexpected(error_ctx{0, error_code::get_wrong_type});
         }
         auto it = data_ + 1;
         context ctx{};
         skip_string_view(ctx, it, end);
         if (bool(ctx.error)) {
            return unexpected(error_ctx{0, ctx.error});
         }
         return std::string_view{data_ + 1, static_cast<size_t>(it - data_ - 1)};
      }
      else if constexpr (std::is_same_v<T, double>) {
         if (!is_number()) {
            return unexpected(error_ctx{0, error_code::get_wrong_type});
         }
         double value{};
         auto [ptr, ec] = glz::from_chars<false>(data_, end, value);
         if (ec != std::errc()) {
            return unexpected(error_ctx{0, error_code::parse_number_failure});
         }
         return value;
      }
      else if constexpr (std::is_same_v<T, float>) {
         if (!is_number()) {
            return unexpected(error_ctx{0, error_code::get_wrong_type});
         }
         float value{};
         auto [ptr, ec] = glz::from_chars<false>(data_, end, value);
         if (ec != std::errc()) {
            return unexpected(error_ctx{0, error_code::parse_number_failure});
         }
         return value;
      }
      else if constexpr (std::is_same_v<T, int64_t>) {
         if (!is_number()) {
            return unexpected(error_ctx{0, error_code::get_wrong_type});
         }
         int64_t value{};
         auto it = data_;
         if (!glz::atoi(value, it, end)) {
            return unexpected(error_ctx{0, error_code::parse_number_failure});
         }
         return value;
      }
      else if constexpr (std::is_same_v<T, uint64_t>) {
         if (!is_number()) {
            return unexpected(error_ctx{0, error_code::get_wrong_type});
         }
         uint64_t value{};
         auto it = data_;
         if (!glz::atoi(value, it, end)) {
            return unexpected(error_ctx{0, error_code::parse_number_failure});
         }
         return value;
      }
      else if constexpr (std::is_same_v<T, int32_t>) {
         auto result = get<int64_t>();
         if (!result) return unexpected(result.error());
         return static_cast<int32_t>(*result);
      }
      else if constexpr (std::is_same_v<T, uint32_t>) {
         auto result = get<uint64_t>();
         if (!result) return unexpected(result.error());
         return static_cast<uint32_t>(*result);
      }
      else {
         static_assert(false_v<T>, "Unsupported type for lazy_json_view::get<T>()");
      }
   }

   // ============================================================================
   // JSON writer for lazy_json_view
   // ============================================================================

   template <auto Opts>
   struct to<JSON, lazy_json_view<Opts>>
   {
      template <auto WriteOpts, class B>
      GLZ_ALWAYS_INLINE static void op(const lazy_json_view<Opts>& view, is_context auto&& ctx, B&& b, auto& ix)
      {
         if (view.has_error()) {
            ctx.error = view.error();
            return;
         }
         if (!view.data()) {
            dump<false>("null", b, ix);
            return;
         }

         auto it = view.data();
         context parse_ctx{};
         skip_value<JSON>::op<opts{}>(parse_ctx, it, view.json_end());
         if (bool(parse_ctx.error)) [[unlikely]] {
            ctx.error = parse_ctx.error;
            return;
         }

         const size_t n = static_cast<size_t>(it - view.data());
         if constexpr (resizable<B>) {
            if (ix + n > b.size()) [[unlikely]] {
               b.resize((std::max)(b.size() * 2, ix + n));
            }
         }
         else {
            if (ix + n > b.size()) [[unlikely]] {
               ctx.error = error_code::buffer_overflow;
               return;
            }
         }
         std::memcpy(&b[ix], view.data(), n);
         ix += n;
      }
   };

   // ============================================================================
   // lazy_json - Main entry point (truly lazy - minimal upfront work)
   // ============================================================================

   /**
    * @brief Create a lazy JSON document - no upfront processing.
    *
    * - Just validates first byte and stores buffer reference - O(1)
    * - All work happens on-demand when accessing fields
    *
    * @tparam Opts Options for parsing
    * @param buffer The JSON text buffer (must remain valid for document lifetime)
    * @return lazy_document on success, error_ctx on failure
    */
   template <auto Opts = opts{}, class Buffer>
   [[nodiscard]] inline expected<lazy_document<Opts>, error_ctx> lazy_json(Buffer&& buffer)
   {
      lazy_document<Opts> doc;
      doc.json_ = buffer.data();
      doc.len_ = buffer.size();

      // Find root value (skip leading whitespace)
      const char* p = buffer.data();
      const char* end = buffer.data() + buffer.size();

      if constexpr (Opts.null_terminated) {
         while (whitespace_table[uint8_t(*p)]) ++p;
      }
      else {
         while (p < end && whitespace_table[uint8_t(*p)]) ++p;
      }

      if (p >= end) {
         return unexpected(error_ctx{0, error_code::unexpected_end});
      }

      // Validate first character is valid JSON start
      const char c = *p;
      if (c != '{' && c != '[' && c != '"' && c != 't' && c != 'f' && c != 'n' && !is_digit(uint8_t(c)) && c != '-') {
         return unexpected(error_ctx{0, error_code::syntax_error});
      }

      doc.root_data_ = p;
      doc.init_root_view(); // Initialize cached root view
      return doc;
   }

   // ============================================================================
   // read_json overload for lazy_json_view (single-pass deserialization)
   // ============================================================================

   /// @brief Read JSON from a lazy_json_view into a C++ type
   /// @tparam T The type to parse into
   /// @tparam Opts The lazy view options
   /// @param value The object to populate
   /// @param view The lazy view to read from
   /// @return Error context if parsing failed
   /// @note This provides the familiar glz::read_json API while using the efficient single-pass read_into internally
   template <class T, opts Opts>
   [[nodiscard]] inline error_ctx read_json(T& value, const lazy_json_view<Opts>& view)
   {
      return view.template read_into<T>(value);
   }

   /// @brief Read JSON from a lazy_json_view rvalue into a C++ type
   /// @note Handles temporaries like glz::read_json(value, doc["field"])
   template <class T, opts Opts>
   [[nodiscard]] inline error_ctx read_json(T& value, lazy_json_view<Opts>&& view)
   {
      return view.template read_into<T>(value);
   }

} // namespace glz
