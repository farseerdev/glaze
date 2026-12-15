// Glaze Library
// For the license information refer to glaze.hpp

#pragma once

// Maximum speed integer to ascii conversion.
// The file and function names are historical: this path used to be driven by a 40 KB table of all 10000 four-digit
// strings. It now writes three digits per step from a 4 KB table (digit_triples below) and gets each group of three
// with a single widening multiply, so it needs a tenth of the table for the same or a lower instruction count.
// Use to_chars from itoa.hpp for smaller code and 400 bytes of tables.
//
// Buffer contract: at most one byte past the returned pointer is written, and never more bytes than the longest
// value of the type needs (10 for uint32_t, 11 for int32_t, 20 for uint64_t and int64_t).
//
// Based on techniques from:
// - https://github.com/ibireme/c_numconv_benchmark/blob/master/src/itoa/itoa_yy.c
// - https://github.com/RealTimeChris/Jsonifier (IToStr.hpp)
// - https://github.com/jeaiii/itoa (digit groups read from the integer part of a fixed-point product)

#include <array>
#include <bit>
#include <cstdint>
#include <cstring>

#if defined(_MSC_VER) && !defined(__SIZEOF_INT128__)
#include <intrin.h>
#endif

#include "glaze/util/inline.hpp"
#include "glaze/util/itoa.hpp" // For shared char_table and digit_pairs

namespace glz
{
   namespace itoa_40kb_impl
   {
      // Reuse tables from itoa.hpp to avoid duplication
      using itoa_impl::char_table;
      using itoa_impl::digit_pairs;

      // The three ASCII digits of every value 0..999, zero padded ("007"), in four bytes per entry so that an entry
      // is addressed with a shift and copied with one 4-byte load and one 4-byte store. The fourth byte is padding:
      // when it is copied it lands where the next group (or the caller's next byte) is written afterwards.
      // A table of bytes, so the layout does not depend on the byte order of the target.
      alignas(64) inline constexpr auto digit_triples = []() consteval {
         std::array<char, 4000> table{};
         for (uint32_t i = 0; i < 1000; ++i) {
            table[i * 4] = char('0' + i / 100);
            table[i * 4 + 1] = char('0' + (i / 10) % 10);
            table[i * 4 + 2] = char('0' + i % 10);
            table[i * 4 + 3] = '0';
         }
         return table;
      }();

      // Three digits followed by one padding byte: the group after this one overwrites the padding.
      GLZ_ALWAYS_INLINE void store_triple(char* dst, uint64_t v) noexcept
      {
         std::memcpy(dst, digit_triples.data() + v * 4, 4);
      }

      // Exactly three digits, for the last group of the longest values of a type (see the buffer contract above).
      GLZ_ALWAYS_INLINE void store_triple_exact(char* dst, uint64_t v) noexcept
      {
         std::memcpy(dst, digit_triples.data() + v * 4, 3);
      }

      // A value that has two or three digits (10 <= v <= 999) written without its leading zero: lz is 1 for two
      // digits, 0 for three. Four bytes are stored, the caller's next group starts at dst + 3 - lz.
      GLZ_ALWAYS_INLINE void store_head_triple(char* dst, uint64_t v, uint64_t lz) noexcept
      {
         std::memcpy(dst, digit_triples.data() + v * 4 + lz, 4);
      }

      // The full 128-bit product of two 64-bit values
      struct wide_product final
      {
         uint64_t high;
         uint64_t low;
      };

      GLZ_ALWAYS_INLINE wide_product multiply_wide(uint64_t a, uint64_t b) noexcept
      {
#if defined(__SIZEOF_INT128__)
         const __uint128_t product = static_cast<__uint128_t>(a) * b;
         return {static_cast<uint64_t>(product >> 64), static_cast<uint64_t>(product)};
#elif defined(_MSC_VER) && defined(_M_X64)
         wide_product product;
         product.low = _umul128(a, b, &product.high);
         return product;
#elif defined(_MSC_VER) && defined(_M_ARM64)
         return {__umulh(a, b), a * b};
#else
         const uint64_t a_high = a >> 32, a_low = uint32_t(a);
         const uint64_t b_high = b >> 32, b_low = uint32_t(b);
         const uint64_t low_low = a_low * b_low;
         const uint64_t high_low = a_high * b_low;
         const uint64_t low_high = a_low * b_high;
         const uint64_t middle = (low_low >> 32) + uint32_t(high_low) + uint32_t(low_high);
         return {a_high * b_high + (high_low >> 32) + (low_high >> 32) + (middle >> 32),
                 (middle << 32) | uint32_t(low_low)};
#endif
      }

      GLZ_ALWAYS_INLINE uint64_t multiply_high(uint64_t a, uint64_t b) noexcept { return multiply_wide(a, b).high; }

      // frac is a fraction in [0, 1) scaled by 2^64. Returns the integer part of frac * 1000 (the next three decimal
      // digits) and leaves the remaining fraction in frac. The 128-bit product is exact, so no error builds up from
      // one group to the next.
      GLZ_ALWAYS_INLINE uint64_t next_triple(uint64_t& frac) noexcept
      {
         const auto product = multiply_wide(frac, 1000);
         frac = product.low;
         return product.high;
      }

      // Multipliers for value / 10^d as an integer part (the leading digits) plus a 64-bit fraction (the remaining d
      // digits, read out with next_triple).
      //
      // 2^64 / 10^d rounded up. The fraction comes out too large by less than value / 2^64, which is harmless while
      // value * 10^d <= 2^64: the d digits read from it are still the exact ones.
      inline constexpr uint64_t reciprocal_1e6 = 18446744073710ULL; // for value < 4 * 10^13
      inline constexpr uint64_t reciprocal_1e9 = 18446744074ULL; // for value < 6 * 10^10

      // Larger values lose too much precision that way, so they are shifted left to use all 64 bits and multiplied by
      // a 64-bit rounding of 2^N / 10^d. Only the high half of the product is needed: its top bits are the leading
      // digits and the bits below are the fraction (`point` of them).
      //
      // The digits are exact when the fraction is at least the true one and too large by less than 10^-d.
      // The high half is rounded down by up to one unit, so the multiplier is rounded up by `1 + slack`, with slack
      // chosen so that the smallest value of the range gains at least that one unit back; the largest value then
      // stays far below the 10^-d bound. 17 and 18 digits have no such slack (the bound is too tight), so the
      // code adds the unit to the product instead.
      struct scaled_reciprocal final
      {
         uint64_t multiplier;
         int shift; // left shift of the value before the multiply
         int point; // number of fraction bits in the high half of the product
      };
      inline constexpr scaled_reciprocal reciprocal_11_12{0x89705f4136b4a606ULL, 24, 53}; // 2^93 / 10^9 + 1 + 110
      inline constexpr scaled_reciprocal reciprocal_13_14{0x8cbccc096f508959ULL, 17, 56}; // 2^103 / 10^12 + 1 + 141
      inline constexpr scaled_reciprocal reciprocal_15_16{0x901d7cf73ab0ad8fULL, 10, 59}; // 2^113 / 10^15 + 1 + 181
      inline constexpr scaled_reciprocal reciprocal_17_18{0x901d7cf73ab0acdaULL, 4, 53}; // 2^113 / 10^15 + 1

      // ==================== one or two digits, three or four digits ====================
      // Same code as to_chars in itoa.hpp: only the two-digit tables are touched.

      GLZ_ALWAYS_INLINE char* u32_2(char* buf, uint32_t val) noexcept
      {
         const uint64_t lz = val < 10;
         // Use OR since val*2 is always even (bit 0 is 0)
         std::memcpy(buf, char_table + ((val * 2) | lz), 2);
         return buf + 2 - lz;
      }

      GLZ_ALWAYS_INLINE char* u32_4(char* buf, uint32_t val) noexcept
      {
         const uint32_t aa = (val * 5243) >> 19;
         const uint64_t lz = val < 1000;
         std::memcpy(buf, char_table + ((aa * 2) | lz), 2);
         std::memcpy(buf + 2 - lz, &digit_pairs[val - aa * 100], 2);
         return buf + 4 - lz;
      }

      GLZ_ALWAYS_INLINE char* u64_2(char* buf, uint64_t val) noexcept
      {
         const uint64_t lz = val < 10;
         std::memcpy(buf, char_table + ((val * 2) | lz), 2);
         return buf + 2 - lz;
      }

      GLZ_ALWAYS_INLINE char* u64_4(char* buf, uint64_t val) noexcept
      {
         const uint64_t aa = (val * 5243ULL) >> 19;
         const uint64_t lz = val < 1000;
         std::memcpy(buf, char_table + ((aa * 2) | lz), 2);
         std::memcpy(buf + 2 - lz, &digit_pairs[val - aa * 100], 2);
         return buf + 4 - lz;
      }

      // ==================== five digits and more ====================
      // Each function handles two digit counts. The leading group has one digit less for the lower count (`lz`),
      // every following group has three digits.
      // Note: `buf + N - lz` is used for the first offset instead of `buf -= lz`, see the note in itoa.hpp.

      // 5 or 6 digits: two or three digits, then three
      GLZ_ALWAYS_INLINE char* digits_5_6(char* buf, uint64_t val) noexcept
      {
         const uint64_t head = (val * 274877907ULL) >> 38; // val / 1000, exact for every val below 2^32
         const uint64_t lz = val < 100000;
         store_head_triple(buf, head, lz);
         buf = buf + 3 - lz;
         store_triple(buf, val - head * 1000);
         return buf + 3;
      }

      // 7 or 8 digits: one or two digits, then two groups of three
      GLZ_ALWAYS_INLINE char* digits_7_8(char* buf, uint64_t val) noexcept
      {
         const auto product = multiply_wide(val, reciprocal_1e6);
         uint64_t frac = product.low;
         const uint64_t lz = val < 10000000;
         std::memcpy(buf, char_table + ((product.high * 2) | lz), 2);
         buf = buf + 2 - lz;
         store_triple(buf, next_triple(frac));
         store_triple(buf + 3, multiply_high(frac, 1000));
         return buf + 6;
      }

      // 9 or 10 digits: no or one digit, then three groups of three.
      // Longest is true where this is the longest value of the type (uint32_t).
      template <bool Longest>
      GLZ_ALWAYS_INLINE char* digits_9_10(char* buf, uint64_t val) noexcept
      {
         const auto product = multiply_wide(val, reciprocal_1e9);
         uint64_t frac = product.low;
         const uint64_t lz = val < 1000000000;
         *buf = char('0' + product.high); // a '0' for 9 digits, the first group then overwrites it
         buf = buf + 1 - lz;
         store_triple(buf, next_triple(frac));
         store_triple(buf + 3, next_triple(frac));
         if constexpr (Longest) {
            store_triple_exact(buf + 6, multiply_high(frac, 1000));
         }
         else {
            store_triple(buf + 6, multiply_high(frac, 1000));
         }
         return buf + 9;
      }

      // 11 or 12 digits: two or three digits, then three groups of three
      GLZ_ALWAYS_INLINE char* digits_11_12(char* buf, uint64_t val) noexcept
      {
         constexpr auto r = reciprocal_11_12;
         const uint64_t scaled = multiply_high(val << r.shift, r.multiplier);
         uint64_t frac = scaled << (64 - r.point);
         const uint64_t lz = val < 100000000000ULL;
         store_head_triple(buf, scaled >> r.point, lz);
         buf = buf + 3 - lz;
         store_triple(buf, next_triple(frac));
         store_triple(buf + 3, next_triple(frac));
         store_triple(buf + 6, multiply_high(frac, 1000));
         return buf + 9;
      }

      // 13 or 14 digits: one or two digits, then four groups of three
      GLZ_ALWAYS_INLINE char* digits_13_14(char* buf, uint64_t val) noexcept
      {
         constexpr auto r = reciprocal_13_14;
         const uint64_t scaled = multiply_high(val << r.shift, r.multiplier);
         uint64_t frac = scaled << (64 - r.point);
         const uint64_t lz = val < 10000000000000ULL;
         std::memcpy(buf, char_table + (((scaled >> r.point) * 2) | lz), 2);
         buf = buf + 2 - lz;
         store_triple(buf, next_triple(frac));
         store_triple(buf + 3, next_triple(frac));
         store_triple(buf + 6, next_triple(frac));
         store_triple(buf + 9, multiply_high(frac, 1000));
         return buf + 12;
      }

      // 15 or 16 digits: no or one digit, then five groups of three
      GLZ_ALWAYS_INLINE char* digits_15_16(char* buf, uint64_t val) noexcept
      {
         constexpr auto r = reciprocal_15_16;
         const uint64_t scaled = multiply_high(val << r.shift, r.multiplier);
         uint64_t frac = scaled << (64 - r.point);
         const uint64_t lz = val < 1000000000000000ULL;
         *buf = char('0' + (scaled >> r.point)); // a '0' for 15 digits, the first group then overwrites it
         buf = buf + 1 - lz;
         store_triple(buf, next_triple(frac));
         store_triple(buf + 3, next_triple(frac));
         store_triple(buf + 6, next_triple(frac));
         store_triple(buf + 9, next_triple(frac));
         store_triple(buf + 12, multiply_high(frac, 1000));
         return buf + 15;
      }

      // 17 or 18 digits: two or three digits, then five groups of three
      GLZ_ALWAYS_INLINE char* digits_17_18(char* buf, uint64_t val) noexcept
      {
         constexpr auto r = reciprocal_17_18;
         const uint64_t scaled = multiply_high(val << r.shift, r.multiplier) + 1;
         uint64_t frac = scaled << (64 - r.point);
         const uint64_t lz = val < 100000000000000000ULL;
         store_head_triple(buf, scaled >> r.point, lz);
         buf = buf + 3 - lz;
         store_triple(buf, next_triple(frac));
         store_triple(buf + 3, next_triple(frac));
         store_triple(buf + 6, next_triple(frac));
         store_triple(buf + 9, next_triple(frac));
         store_triple(buf + 12, multiply_high(frac, 1000));
         return buf + 15;
      }

      // 19 or 20 digits: one or two digits and three groups of three for val / 10^9, three more groups for the rest
      GLZ_ALWAYS_INLINE char* digits_19_20(char* buf, uint64_t val) noexcept
      {
         const uint64_t high = val / 1000000000;
         const uint64_t low = val - high * 1000000000;
         const auto product = multiply_wide(high, reciprocal_1e9); // high < 2^64 / 10^9
         uint64_t frac = product.low;
         const uint64_t lz = val < 10000000000000000000ULL;
         std::memcpy(buf, char_table + ((product.high * 2) | lz), 2);
         buf = buf + 2 - lz;
         store_triple(buf, next_triple(frac));
         store_triple(buf + 3, next_triple(frac));
         const uint64_t last_of_high = multiply_high(frac, 1000);
         store_triple(buf + 6, last_of_high);
         const auto low_product = multiply_wide(low, reciprocal_1e6);
         frac = low_product.low;
         store_triple(buf + 9, low_product.high);
         store_triple(buf + 12, next_triple(frac));
         store_triple_exact(buf + 15, multiply_high(frac, 1000));
         return buf + 18;
      }
   } // namespace itoa_40kb_impl

   // ==================== Public API ====================
   // Maximum speed integer to chars (three digits per step from a 4 KB table)
   // Use to_chars from itoa.hpp for smaller code size

   template <class T>
      requires std::same_as<std::remove_cvref_t<T>, uint32_t>
   GLZ_ALWAYS_INLINE char* to_chars_40kb(char* buf, T val) noexcept
   {
      using namespace itoa_40kb_impl;
      if (val < 10000) {
         if (val < 100)
            return u32_2(buf, val);
         else
            return u32_4(buf, val);
      }
      else if (val < 100000000) {
         if (val < 1000000)
            return digits_5_6(buf, val);
         else
            return digits_7_8(buf, val);
      }
      else {
         return digits_9_10<true>(buf, val);
      }
   }

   template <class T>
      requires std::same_as<std::remove_cvref_t<T>, int32_t>
   GLZ_ALWAYS_INLINE char* to_chars_40kb(char* buf, T val) noexcept
   {
      *buf = '-';
      return to_chars_40kb(buf + (val < 0),
                           static_cast<uint32_t>((static_cast<uint32_t>(val) ^ (val >> 31)) - (val >> 31)));
   }

   template <class T>
      requires std::same_as<std::remove_cvref_t<T>, uint64_t>
   GLZ_ALWAYS_INLINE char* to_chars_40kb(char* buf, T val) noexcept
   {
      using namespace itoa_40kb_impl;
      if (val < 10000) {
         if (val < 100)
            return u64_2(buf, val);
         else
            return u64_4(buf, val);
      }
      else if (val < 100000000) {
         if (val < 1000000)
            return digits_5_6(buf, val);
         else
            return digits_7_8(buf, val);
      }
      else if (val < 1000000000000ULL) {
         if (val < 10000000000ULL)
            return digits_9_10<false>(buf, val);
         else
            return digits_11_12(buf, val);
      }
      else if (val < 10000000000000000ULL) {
         if (val < 100000000000000ULL)
            return digits_13_14(buf, val);
         else
            return digits_15_16(buf, val);
      }
      else if (val < 1000000000000000000ULL) {
         return digits_17_18(buf, val);
      }
      else {
         return digits_19_20(buf, val);
      }
   }

   template <class T>
      requires std::same_as<std::remove_cvref_t<T>, int64_t>
   GLZ_ALWAYS_INLINE char* to_chars_40kb(char* buf, T val) noexcept
   {
      *buf = '-';
      return to_chars_40kb(buf + (val < 0),
                           static_cast<uint64_t>((static_cast<uint64_t>(val) ^ (val >> 63)) - (val >> 63)));
   }

} // namespace glz
