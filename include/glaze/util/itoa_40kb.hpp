// Glaze Library
// For the license information refer to glaze.hpp

#pragma once

// Maximum speed integer to ascii conversion.
// The file and function names are historical: this path used to be driven by a 40 KB table of all 10000 four-digit
// strings. It now writes three digits per step from a 4 KB table (digit_triples below) and gets each group of three
// with a single widening multiply, so it needs a tenth of the table for the same or a lower instruction count.
// 64-bit values of 11 and more digits are converted sixteen digits at a time with vector instructions where the
// build has them (SSE4.1, NEON). An x86-64 build without SSE4.1 does that for 13 and more digits with AVX-512 IFMA
// and VBMI when the CPU the program runs on has those (checked once, see avx512_digits_available).
// Use to_chars from itoa.hpp for smaller code and 400 bytes of tables.
//
// Buffer contract: a call never writes more bytes than the longest value of the type needs (10 for uint32_t, 11 for
// int32_t, 20 for uint64_t and int64_t), whatever the value. The bytes between the returned pointer and that limit
// are not specified: the vector conversions always store sixteen bytes.
//
// Based on techniques from:
// - https://github.com/ibireme/c_numconv_benchmark/blob/master/src/itoa/itoa_yy.c
// - https://github.com/RealTimeChris/Jsonifier (IToStr.hpp)
// - https://github.com/jeaiii/itoa (digit groups read from the integer part of a fixed-point product)
// - http://0x80.pl/articles/sse-itoa.html (digits split in halves inside vector lanes)
// - https://lemire.me/blog/2022/03/28/converting-integers-to-decimal-strings-faster-with-avx-512/

#include <array>
#include <bit>
#include <cstdint>
#include <cstring>

#if defined(_MSC_VER) && !defined(__SIZEOF_INT128__)
#include <intrin.h>
#endif

#include "glaze/util/inline.hpp"
#include "glaze/util/itoa.hpp" // For shared char_table and digit_pairs

// Select the sixteen-digit conversion that this build can use. GLZ_DISABLE_SIMD turns all of them off.
#if !defined(GLZ_DISABLE_SIMD)
#if defined(__x86_64__) || defined(_M_X64)
#if defined(__SSE4_1__) || defined(__AVX2__)
#include <immintrin.h>
#define GLZ_ITOA_SIXTEEN_DIGITS_SSE 1
#elif defined(__clang__) || defined(__GNUC__)
// The build does not allow the SSE4.1 one. The AVX-512 one is compiled into a function of its own, which the build
// flags do not have to allow, and used when the CPU the program runs on has the instructions.
// A build that allows SSE4.1 does not use it: that build inlines the SSE4.1 conversion, and the call of a separate
// function costs more than the shorter AVX-512 conversion saves.
#include <immintrin.h>
#define GLZ_ITOA_SIXTEEN_DIGITS_AVX512_AT_RUN_TIME 1
#endif
#elif defined(__aarch64__) && defined(__ARM_NEON) && defined(__BYTE_ORDER__) && \
   (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
#include <arm_neon.h>
#define GLZ_ITOA_SIXTEEN_DIGITS_NEON 1
#endif
#endif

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

      // ==================== sixteen digits at once ====================
      // A value below 10^16 is given as its two halves below 10^8: val % 10^8 in the low 32 bits and val / 10^8 in
      // the high 32 bits. store_sixteen writes its sixteen digits without the first `skip` of them, always 16
      // bytes: what follows the last digit is not specified.

#if defined(GLZ_ITOA_SIXTEEN_DIGITS_SSE) || defined(GLZ_ITOA_SIXTEEN_DIGITS_NEON)
#define GLZ_ITOA_SIXTEEN_DIGITS 1
      // Each half sits in a 64-bit lane and is split three times: into two values below 10^4, each of those into
      // two below 100, each of those into two digits. Every split is quotient = value * reciprocal >> shift for
      // all lanes at once, and then value + quotient * (lane_half - divisor), which leaves the remainder in the
      // low half of the lane and the quotient in the high half. The less significant part is always the lower
      // one, so the sixteen digits come out in reverse order, the last digit in byte 0.
      //
      // The byte shuffle that puts them in reading order also drops the leading zeros: its index vector is loaded
      // from reading_order at offset `skip`. An index with the top bit set gives a zero byte.
      //
      // leading_zero_digits gives `skip` for 10^10 <= val < 10^16 without a branch. Values with the same number of
      // leading zero bits have one of two digit counts: d for values below a power of ten and d + 1 for values
      // from that power on (or only d when no power of ten falls among them). The entry for that number of zero bits is
      // (16 - d) * 2^54 + 10^d - 1: subtracting val leaves 16 - d in the bits from 54 up while val is below 10^d, and
      // one less from 10^d on. val is below 2^54, so the subtraction cannot reach further down.
      //
      // Both tables are one object so that one address serves both. reading_order is padded to the size of ten
      // entries of leading_zero_digits: those values have 10 to 30 leading zero bits, so the entry for a value is
      // at eight times its number of leading zero bits from the start of the object.
      struct sixteen_digit_tables final
      {
         std::array<uint8_t, 80> reading_order;
         std::array<uint64_t, 21> leading_zero_digits;
      };
      alignas(64) inline constexpr sixteen_digit_tables sixteen = []() consteval {
         sixteen_digit_tables tables{};
         for (size_t i = 0; i < 32; ++i) {
            tables.reading_order[i] = i < 16 ? uint8_t(15 - i) : uint8_t(128);
         }
         for (int zero_bits = 10; zero_bits <= 30; ++zero_bits) {
            const uint64_t smallest = uint64_t(1) << (63 - zero_bits);
            const uint64_t largest = smallest * 2 - 1;
            uint64_t digits = 1, power = 10; // power is 10^digits
            while (power <= smallest) {
               power *= 10;
               ++digits;
            }
            const uint64_t threshold = power <= largest ? power - 1 : (uint64_t(1) << 54) - 1;
            tables.leading_zero_digits[size_t(zero_bits - 10)] = ((16 - digits) << 54) + threshold;
         }
         return tables;
      }();
#endif

#if defined(GLZ_ITOA_SIXTEEN_DIGITS_SSE)
      GLZ_ALWAYS_INLINE void store_sixteen(char* buf, uint64_t halves, uint64_t skip) noexcept
      {
         __m128i x = _mm_cvtepu32_epi64(_mm_cvtsi64_si128(int64_t(halves)));
         // 64-bit lanes below 10^8 -> 32-bit lanes below 10^4
         __m128i q = _mm_srli_epi64(_mm_mul_epu32(x, _mm_set1_epi64x(0xD1B71759)), 45); // 2^45 / 10^4, rounded up
         x = _mm_add_epi64(x, _mm_mul_epu32(q, _mm_set1_epi64x(0x100000000LL - 10000)));
         // -> 16-bit lanes below 100
         q = _mm_srli_epi16(_mm_mulhi_epu16(x, _mm_set1_epi16(5243)), 3); // 2^19 / 100, rounded up
         x = _mm_add_epi32(x, _mm_mullo_epi32(q, _mm_set1_epi32(0x10000 - 100)));
         // -> bytes below 10
         q = _mm_mulhi_epu16(x, _mm_set1_epi16(6554)); // 2^16 / 10, rounded up
         x = _mm_add_epi16(x, _mm_mullo_epi16(q, _mm_set1_epi16(0x100 - 10)));
         const __m128i order = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sixteen.reading_order.data() + skip));
         x = _mm_or_si128(_mm_shuffle_epi8(x, order), _mm_set1_epi8('0'));
         _mm_storeu_si128(reinterpret_cast<__m128i*>(buf), x);
      }
#elif defined(GLZ_ITOA_SIXTEEN_DIGITS_NEON)
      GLZ_ALWAYS_INLINE void store_sixteen(char* buf, uint64_t halves, uint64_t skip) noexcept
      {
         const uint32x2_t x8 = vcreate_u32(halves);
         // two values below 10^8 -> 32-bit lanes below 10^4
         // vqdmulh is (2 * a * b) >> 32: with 1759218605 (2^44 / 10^4, rounded up) and 13 more bits shifted out
         // that is value / 10^4
         const uint32x2_t q8 =
            vshr_n_u32(vreinterpret_u32_s32(vqdmulh_s32(vreinterpret_s32_u32(x8), vdup_n_s32(1759218605))), 13);
         const uint32x2_t r8 = vmls_u32(x8, q8, vdup_n_u32(10000));
         uint32x4_t x4 = vcombine_u32(vzip1_u32(r8, q8), vzip2_u32(r8, q8));
         // -> 16-bit lanes below 100. vqdmulh is (2 * a * b) >> 32, here value * 5243 >> 19
         const uint32x4_t q4 = vreinterpretq_u32_s32(vqdmulhq_s32(vreinterpretq_s32_u32(x4), vdupq_n_s32(5243 << 12)));
         x4 = vmlaq_u32(x4, q4, vdupq_n_u32(0x10000 - 100));
         // -> bytes below 10. (2 * a * b) >> 16, here value * 103 >> 10
         const uint16x8_t x2 = vreinterpretq_u16_u32(x4);
         const uint16x8_t q2 = vreinterpretq_u16_s16(vqdmulhq_s16(vreinterpretq_s16_u16(x2), vdupq_n_s16(103 << 5)));
         const uint8x16_t reversed = vreinterpretq_u8_u16(vmlaq_u16(x2, q2, vdupq_n_u16(0x100 - 10)));
         const uint8x16_t order = vld1q_u8(sixteen.reading_order.data() + skip);
         vst1q_u8(reinterpret_cast<uint8_t*>(buf), vorrq_u8(vqtbl1q_u8(reversed, order), vdupq_n_u8('0')));
      }
#endif

      // The digits above the last sixteen of a 19 or 20 digit value: 100 to 1844, so a fourth digit is always '1'
      GLZ_ALWAYS_INLINE char* head_3_4(char* buf, uint64_t head) noexcept
      {
         const uint64_t lz = head < 1000;
         *buf = '1';
         store_triple(buf + 1 - lz, lz ? head : head - 1000);
         return buf + 4 - lz;
      }

      // The quotient of a value below 2^38 and 10^8, from a 64-bit product. 1441151881 is 2^49 / 5^8, rounded up.
      GLZ_ALWAYS_INLINE uint64_t divide_by_1e8(uint64_t value) noexcept { return ((value >> 8) * 1441151881) >> 49; }

#if defined(GLZ_ITOA_SIXTEEN_DIGITS)
      // val / 10^8 for every 64-bit val. Compilers turn `val / 100000000` into this multiplication as well, but
      // the conversion of 17 and 18 digits measured slower on Apple cores when this was written as a division.
      GLZ_ALWAYS_INLINE uint64_t divide_64_by_1e8(uint64_t val) noexcept
      {
         return multiply_high(val, 0xABCC77118461CEFDULL) >> 26; // 2^90 / 10^8, rounded up
      }

      // 11 to 16 digits. high is val / 10^8. Stores 16 bytes. The number of digits is taken from the table and not
      // from the converted digits, so that the returned pointer does not wait for the conversion.
      GLZ_ALWAYS_INLINE char* digits_11_to_16(char* buf, uint64_t val, uint64_t high) noexcept
      {
         const uint64_t halves = val + high * (0x100000000ULL - 100000000); // val % 10^8 | high << 32
         const uint64_t skip = (sixteen.leading_zero_digits[size_t(std::countl_zero(val) - 10)] - val) >> 54;
         store_sixteen(buf, halves, skip);
         return buf + 16 - skip;
      }

      // 17 and 18 digits, or 19 and 20: one to four digits, then sixteen. upper is val / 10^8.
      template <bool Is_19_20>
      GLZ_ALWAYS_INLINE char* sixteen_after_head(char* buf, uint64_t val, uint64_t upper) noexcept
      {
         const uint64_t head = divide_by_1e8(upper);
         const uint64_t halves = (val - upper * 100000000) | ((upper - head * 100000000) << 32);
         buf = Is_19_20 ? head_3_4(buf, head) : u64_2(buf, head);
         store_sixteen(buf, halves, 0);
         return buf + 16;
      }
#endif

#if defined(GLZ_ITOA_SIXTEEN_DIGITS_AVX512_AT_RUN_TIME)
      // ==================== AVX-512 IFMA and VBMI, chosen when the program starts ====================
      GLZ_ALWAYS_INLINE void cpuid(uint32_t leaf, uint32_t subleaf, uint32_t& a, uint32_t& b, uint32_t& c,
                                   uint32_t& d) noexcept
      {
         __asm__("cpuid" : "=a"(a), "=b"(b), "=c"(c), "=d"(d) : "a"(leaf), "c"(subleaf));
      }

      inline bool cpu_has_avx512_ifma_vbmi() noexcept
      {
         uint32_t a, b, c, d;
         cpuid(0, 0, a, b, c, d);
         if (a < 7) return false;
         cpuid(1, 0, a, b, c, d);
         if (!(c & (1u << 27))) return false; // the operating system does not save extended registers
         uint32_t xcr0_low, xcr0_high;
         __asm__("xgetbv" : "=a"(xcr0_low), "=d"(xcr0_high) : "c"(0));
         if ((xcr0_low & 0xE6) != 0xE6) return false; // the operating system does not save the 512-bit registers
         cpuid(7, 0, a, b, c, d);
         const bool avx512f = b & (1u << 16);
         const bool avx512ifma = b & (1u << 21);
         const bool avx512vbmi = c & (1u << 1);
         return avx512f && avx512ifma && avx512vbmi;
      }

      // Read on every conversion of a value of 13 or more digits. A conversion that runs before this is initialized
      // (from another static initializer) sees false and takes the other path, which gives the same output.
      inline const bool avx512_digits_available = cpu_has_avx512_ifma_vbmi();

      // 2^52 / 10^exponent, rounded up
      consteval uint64_t reciprocal_52(int exponent)
      {
         uint64_t power = 1;
         for (int i = 0; i < exponent; ++i) power *= 10;
         return (uint64_t(1) << 52) / power + 1;
      }

      // The permute index for sixteen digits in reading order, loaded at the offset of the first digit to keep.
      // Digit j of the first eight is byte 8 * j of the first source, bit 6 of an index selects the second source.
      // The entries after the sixteenth are read for the bytes after the last digit.
      alignas(32) inline constexpr std::array<uint8_t, 32> reading_order_avx512 = {
         56, 48, 40, 32, 24, 16, 8, 0, 64 + 56, 64 + 48, 64 + 40, 64 + 32, 64 + 24, 64 + 16, 64 + 8, 64 + 0};

      // 13 to 20 digits (val >= 10^12). Stores 16 bytes after the digits above the last sixteen, if there are any.
      //
      // vpmadd52 multiplies the low 52 bits of two 64-bit lanes and adds the low or the high 52 bits of the
      // 104-bit product to a third lane. For a value n below 10^8 broadcast to eight lanes, the low 52 bits of
      // n * (2^52 / 10^(j + 1), rounded up) are the fraction of n / 10^(j + 1), and the high 52 bits of that
      // fraction times 10 are digit j of n. 52 bits are one too few to do the same for the first of eight digits,
      // which is n / 10^7 and read directly from the high half of one product.
      // Two such groups of eight lanes give sixteen digits, and one byte permute puts them in reading order and
      // drops the leading zeros.
      __attribute__((target("avx512f,avx512ifma,avx512vbmi"))) inline char* digits_13_to_20_avx512(
         char* buf, uint64_t val) noexcept
      {
         uint64_t high = val / 100000000; // 5 to 12 digits
         const uint64_t low = val - high * 100000000;
         uint64_t skip = 0;
         if (high < 100000000) {
            // The number of digits is taken from comparisons and not from the converted digits, so that the
            // returned pointer does not wait for the conversion.
            skip = high < 1000000 ? 2 + (high < 100000) : (high < 10000000);
         }
         else {
            const uint64_t head = divide_by_1e8(high);
            high -= head * 100000000;
            buf = head < 100 ? u64_2(buf, head) : head_3_4(buf, head);
         }
         const __m512i fraction_of =
            _mm512_setr_epi64(reciprocal_52(1), reciprocal_52(2), reciprocal_52(3), reciprocal_52(4), reciprocal_52(5),
                              reciprocal_52(6), reciprocal_52(7), 1);
         const __m512i digit_of = _mm512_setr_epi64(10, 10, 10, 10, 10, 10, 10, reciprocal_52(7));
         const __m512i zero = _mm512_setzero_si512();
         const __m512i ascii_zero = _mm512_set1_epi64('0');
         const __m512i high_fractions = _mm512_madd52lo_epu64(zero, _mm512_set1_epi64(int64_t(high)), fraction_of);
         const __m512i low_fractions = _mm512_madd52lo_epu64(zero, _mm512_set1_epi64(int64_t(low)), fraction_of);
         const __m512i high_digits = _mm512_madd52hi_epu64(ascii_zero, high_fractions, digit_of);
         const __m512i low_digits = _mm512_madd52hi_epu64(ascii_zero, low_fractions, digit_of);
         const __m128i order = _mm_loadu_si128(reinterpret_cast<const __m128i*>(reading_order_avx512.data() + skip));
         const __m512i digits = _mm512_permutex2var_epi8(high_digits, _mm512_castsi128_si512(order), low_digits);
         _mm_storeu_si128(reinterpret_cast<__m128i*>(buf), _mm512_castsi512_si128(digits));
         return buf + 16 - skip;
      }
#endif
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
#if defined(GLZ_ITOA_SIXTEEN_DIGITS_NEON)
      // This order tests for nine and more digits before three to eight digits. Long values then pass one taken
      // branch less, which saves about one cycle in five on Apple cores. One and two digits are still tested first,
      // because they lose a cycle otherwise. x86-64 builds keep the ascending order: the other order gained little
      // for long values there and made short values slower.
      if (val < 100) return u64_2(buf, val);
      if (val < 100000000) {
         if (val < 10000)
            return u64_4(buf, val);
         else if (val < 1000000)
            return digits_5_6(buf, val);
         else
            return digits_7_8(buf, val);
      }
#else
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
#endif
#if defined(GLZ_ITOA_SIXTEEN_DIGITS)
      // [[likely]] is here to control the order of the code, not because these values are more common. It puts the
      // conversion of 11 to 16 digits directly after its comparisons. The other lengths are one taken branch away.
      else if (val >= 10000000000ULL) [[likely]] {
         // Every length from here on starts by computing val / 10^8
         const uint64_t high = divide_64_by_1e8(val);
         if (high < 100000000) [[likely]]
            return digits_11_to_16(buf, val, high);
         else if (val < 1000000000000000000ULL)
            return sixteen_after_head<false>(buf, val, high);
         else
            return sixteen_after_head<true>(buf, val, high);
      }
      else {
         return digits_9_10<false>(buf, val);
      }
#else
      else if (val < 1000000000000ULL) {
         if (val < 10000000000ULL)
            return digits_9_10<false>(buf, val);
         else
            return digits_11_12(buf, val);
      }
#if defined(GLZ_ITOA_SIXTEEN_DIGITS_AVX512_AT_RUN_TIME)
      else if (avx512_digits_available) {
         return digits_13_to_20_avx512(buf, val);
      }
#endif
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
#endif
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
