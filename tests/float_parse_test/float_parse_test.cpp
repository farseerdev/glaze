// Glaze Library
// For the license information refer to glaze.hpp

// Tests of the powers of five used by the decimal-to-binary conversion in
// fast_float.hpp:
//   - Every power, upper and lower 64 bits, equals the value computed here
//     with plain big-integer arithmetic.
//   - For every exponent, inputs that need the lower 64 bits parse to the
//     same double as std::strtod.

#include <bit>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "glaze/util/fast_float.hpp"

namespace
{
   int failures = 0;

   // A non-negative integer as 32-bit limbs, lowest first.
   using big = std::vector<uint32_t>;

   void multiply(big& x, uint32_t factor)
   {
      uint64_t carry = 0;
      for (auto& limb : x) {
         carry += uint64_t(limb) * factor;
         limb = uint32_t(carry);
         carry >>= 32;
      }
      if (carry) x.push_back(uint32_t(carry));
   }

   void divide(big& x, uint32_t divisor)
   {
      uint64_t remainder = 0;
      for (size_t i = x.size(); i-- > 0;) {
         remainder = (remainder << 32) | x[i];
         x[i] = uint32_t(remainder / divisor);
         remainder %= divisor;
      }
      while (x.size() > 1 && x.back() == 0) x.pop_back();
   }

   void add_one(big& x)
   {
      for (auto& limb : x) {
         if (++limb != 0) return;
      }
      x.push_back(1);
   }

   int bit_length(const big& x) { return int(x.size() - 1) * 32 + (32 - std::countl_zero(x.back())); }

   bool bit(const big& x, int position)
   {
      if (position < 0 || size_t(position / 32) >= x.size()) return false;
      return (x[size_t(position / 32)] >> (position % 32)) & 1;
   }

   big power_of_two(int exponent)
   {
      big x(size_t(exponent / 32 + 1), 0);
      x.back() = uint32_t(1) << (exponent % 32);
      return x;
   }

   struct power
   {
      uint64_t high{};
      uint64_t low{};
   };

   // The 128 bits of x that start at its highest set bit. Bits below the end of x count as zero.
   power top_128_bits(const big& x)
   {
      const int top = bit_length(x) - 1;
      power result;
      for (int i = 0; i < 64; ++i) {
         result.high = (result.high << 1) | uint64_t(bit(x, top - i));
         result.low = (result.low << 1) | uint64_t(bit(x, top - 64 - i));
      }
      return result;
   }

   // 5^exponent as a 128-bit value with the top bit set. Powers that do not fit are truncated, except that
   // 5^-27 to 5^-1 are rounded up.
   power reference_power_of_five(int exponent)
   {
      big five_to_n{1};
      for (int i = 0; i < (exponent < 0 ? -exponent : exponent); ++i) multiply(five_to_n, 5);
      if (exponent >= 0) return top_128_bits(five_to_n);

      const int bits = bit_length(five_to_n);
      big quotient = power_of_two(exponent >= -27 ? bits + 127 : 2 * bits + 128);
      for (int i = 0; i < -exponent; ++i) divide(quotient, 5);
      add_one(quotient);
      return top_128_bits(quotient);
   }

   void test_powers_of_five()
   {
      using glz::fast_float::powers;
      for (int exponent = powers::smallest_power_of_five; exponent <= powers::largest_power_of_five; ++exponent) {
         const int index = exponent - powers::smallest_power_of_five;
         const power expected = reference_power_of_five(exponent);
         const uint64_t high = powers::power_of_five_high[index];
         const uint64_t low = powers::power_of_five_low(index);
         if (high != expected.high || low != expected.low) {
            std::printf("FAIL 5^%d: got %016" PRIx64 " %016" PRIx64 ", expected %016" PRIx64 " %016" PRIx64 "\n",
                        exponent, high, low, expected.high, expected.low);
            ++failures;
         }
      }
   }

   uint64_t random_state = 0x2545f4914f6cdd1dULL;

   uint64_t next_random()
   {
      uint64_t z = (random_state += 0x9e3779b97f4a7c15ULL);
      z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
      z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
      return z ^ (z >> 31);
   }

   // True when the conversion of digits * 10^exponent to double cannot be decided from the upper 64 bits of the
   // power of five alone.
   bool needs_low_word(uint64_t digits, int exponent)
   {
      using namespace glz::fast_float;
      const uint64_t normalized = digits << leading_zeroes(digits);
      const value128 product =
         full_multiplication(normalized, powers::power_of_five_high[exponent - powers::smallest_power_of_five]);
      return (product.high & 0x1FF) == 0x1FF;
   }

   void test_inputs_that_need_the_low_word()
   {
      using glz::fast_float::powers;
      for (int exponent = powers::smallest_power_of_five; exponent <= powers::largest_power_of_five; ++exponent) {
         for (int found = 0; found < 8;) {
            const uint64_t digits = 1000000000000000000ULL + next_random() % 9000000000000000000ULL;
            if (!needs_low_word(digits, exponent)) continue;
            ++found;

            char text[64];
            const int length = std::snprintf(text, sizeof(text), "%" PRIu64 "e%d", digits, exponent);
            double parsed = 0;
            const auto result = glz::fast_float::from_chars(text, text + length, parsed);
            const double expected = std::strtod(text, nullptr);
            if (result.ptr != text + length || std::memcmp(&parsed, &expected, sizeof(double)) != 0) {
               std::printf("FAIL %s: got %a, expected %a\n", text, parsed, expected);
               ++failures;
            }
         }
      }
   }
}

int main()
{
   test_powers_of_five();
   test_inputs_that_need_the_low_word();
   if (failures) {
      std::printf("%d failures\n", failures);
      return 1;
   }
   std::printf("float_parse_test passed\n");
   return 0;
}
