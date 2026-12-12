/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * SPDX-FileCopyrightText: 2026 EA5JQP
 */
/*
 * npu_bench: how fast are batch-1 int8 matrix-vector products on the CSK6?
 *
 * The workload is a small GRU-based neural vocoder's subframe network: 13
 * matrix-vector products per 2.5 ms subframe (~746k weights, each used once
 * per subframe, ~300M multiply-accumulates per second). This benchmark times exactly those
 * shapes, batch 1, on
 *   - the NPU through libluna (both operand orientations, int32 and int8
 *     outputs, int4 weights), with every operand in HiFi4 Data RAM 1;
 *   - the HiFi4 with a hand-written intrinsics kernel (int8 weights, int16
 *     activations), weights in Data RAM 1 and in PSRAM;
 *   - the HiFi4 with plain C (int8 and float), for reference;
 * plus the fixed cost of one NPU call, a whole subframe on the NPU and on the
 * HiFi4, and whether the NPU can read operands from PSRAM at all.
 * Budget: one subframe = 2.5 ms = 750,000 CP cycles at 300 MHz.
 *
 * No XOS: main() runs everything once, then spins.
 *
 * Results (HiFi4 Data RAM 1, readable over SWD at AP 0x28060000):
 *   +0x00  magic 0x4E50424E ("NPBN"), CP Hz, NPU Hz, record count
 *   +0x10  records of 8 words (struct rec): test << 8 | layer, N, K,
 *          cycles of the first run, minimum cycles of RUNS runs, luna return
 *          code of the last run, elements wrong vs. the CPU reference,
 *          elements compared
 * Decode: apps/npu_bench/read_results.sh.
 * DIAG0 (AP 0x280BF00C): 0xBE00ttll while test tt runs on layer ll, then
 * 0x900D0000 | record count when done.
 */
#include <stdint.h>
#include <string.h>

#if defined(__clang__) || defined(__XCC__)
#include <xtensa/tie/xt_hifi4.h>
#endif

#include "ClockManager.h"
#include "c62_diag.h"
#include "luna.h"
#include "luna_matrix_math.h"

/* ---- memory ----------------------------------------------------------------
 *
 * Data RAM 1 from 0x5FE00000 (NPU address 0) up to .sharedmem (0x5FEA0000)
 * is not used by the linker: the weights, inputs and outputs live there.
 */
#define DRAM1_WEIGHTS ((int8_t *)0x5FE00000)	/* 256 KB */
#define DRAM1_X8      ((int8_t *)0x5FE40000)
#define DRAM1_X16     ((int16_t *)0x5FE41000)
#define DRAM1_XF      ((float *)0x5FE42000)
#define DRAM1_OUT32   ((int32_t *)0x5FE44000)
#define DRAM1_OUT8    ((int8_t *)0x5FE45000)
#define WEIGHT_BYTES  0x40000

#define RESULTS       ((volatile uint32_t *)0x5FE60000)	/* AP 0x28060000 */
#define RESULTS_MAGIC 0x4E50424Eu
#define MAX_RECS      200

static int8_t s_psram_weights[WEIGHT_BYTES] __attribute__((aligned(64)));
static int32_t s_ref[1024];

#define RUNS 5

/* The 13 layer shapes of the subframe network.
 * GRUs as one product over [input, state]: 3H x (in + H). */
struct layer {
	uint16_t n, k;		/* outputs, inputs */
};

static const struct layer s_layers[] = {
	{ 192, 328 },	/*  0 fwc0 (FWConv, k=2) */
	{ 192, 192 },	/*  1 fwc0 GLU gate */
	{ 480, 432 },	/*  2 gru1: 3*160 x (272 + 160) */
	{ 160, 160 },	/*  3 gru1 GLU */
	{ 384, 368 },	/*  4 gru2: 3*128 x (240 + 128) */
	{ 128, 128 },	/*  5 gru2 GLU */
	{ 384, 336 },	/*  6 gru3: 3*128 x (208 + 128) */
	{ 128, 128 },	/*  7 gru3 GLU */
	{ 128, 688 },	/*  8 skip_dense */
	{ 128, 128 },	/*  9 skip GLU */
	{  40, 128 },	/* 10 sig_dense_out */
	{   4, 192 },	/* 11 gain_dense_out */
	{   1,  80 },	/* 12 cond_gain_dense */
};
#define NLAYERS (sizeof(s_layers) / sizeof(s_layers[0]))

enum test {
	T_NPU_A32 = 1,	/* NPU: W (N x K) * x (K x 1), int32 out */
	T_NPU_B32,	/* NPU: x (1 x K) * W^T (K x N), int32 out */
	T_NPU_A8,	/* NPU: as A, int8 out (shift 8) */
	T_NPU_B8,	/* NPU: as B, int8 out (shift 8) */
	T_NPU_B4,	/* NPU: as B, int4 weights (q7q3), int8 out; layout guessed */
	T_HIFI4,	/* HiFi4 intrinsics, W in Data RAM 1 */
	T_HIFI4_PSRAM,	/* HiFi4 intrinsics, W in PSRAM */
	T_C_INT8,	/* plain C, int8 */
	T_C_FLOAT,	/* plain C, float (only layers with 4*N*K <= 256 KB) */
	T_NPU_OVERHEAD,	/* NPU 1x4x1 product: the fixed cost of a call */
	T_SUB_NPU_A32,	/* whole subframe (all 13 layers), NPU A int32 */
	T_SUB_NPU_B32,	/* whole subframe, NPU B int32 */
	T_SUB_HIFI4,	/* whole subframe, HiFi4 intrinsics, W in Data RAM 1 */
	T_SUB_HIFI4_PSRAM, /* whole subframe, HiFi4 intrinsics, W in PSRAM */
	T_NPU_PSRAM_A32,	/* NPU A int32 with W in PSRAM: does the NPU see it? */
	T_NPU_OFFSET_A32,	/* NPU A int32, W at Data RAM 1 + 192 KB */
	T_NPU_SPLIT_A32,	/* NPU A int32, gru1 in 4 calls of 120 rows (< 64 KB each) */
};

struct rec {
	uint32_t id, n, k, first, min;
	int32_t ret;
	uint32_t bad, compared;
};

static uint32_t s_nrecs;

/* libluna calls printf() on error paths; the min-rt printf may trap. */
int printf(const char *fmt, ...)
{
	(void)fmt;
	return 0;
}

static inline uint32_t ccount(void)
{
	uint32_t c;
	__asm__ volatile("rsr.ccount %0" : "=a"(c));
	return c;
}

static void record(enum test t, uint32_t layer, uint32_t n, uint32_t k,
		   uint32_t first, uint32_t min, int32_t ret, uint32_t bad, uint32_t compared)
{
	if (s_nrecs >= MAX_RECS)
		return;
	volatile uint32_t *r = RESULTS + 4 + s_nrecs * 8;
	r[0] = (uint32_t)t << 8 | layer;
	r[1] = n;
	r[2] = k;
	r[3] = first;
	r[4] = min;
	r[5] = (uint32_t)ret;
	r[6] = bad;
	r[7] = compared;
	s_nrecs++;
	RESULTS[3] = s_nrecs;
}

static void progress(enum test t, uint32_t layer)
{
	c62_diag0(0xBE000000u | (uint32_t)t << 8 | layer);
}

/* ---- test data ---------------------------------------------------------- */

static int8_t w_val(uint32_t n, uint32_t k)
{
	return (int8_t)((n * 31u + k * 17u + (n * k) % 7u) % 255u) - 127;
}

static int8_t x_val(uint32_t k)
{
	return (int8_t)((k * 13u) % 61u) - 30;
}

static int8_t w4_val(uint32_t n, uint32_t k)
{
	return (int8_t)((n * 3u + k * 5u) % 15u) - 7;	/* -7..7 */
}

/* W row-major N x K (orientation A) or transposed K x N (orientation B) */
static void fill_weights(int8_t *w, const struct layer *l, int transposed)
{
	for (uint32_t n = 0; n < l->n; n++)
		for (uint32_t k = 0; k < l->k; k++)
			w[transposed ? k * l->n + n : n * l->k + k] = w_val(n, k);
}

static void reference(const struct layer *l, int int4)
{
	for (uint32_t n = 0; n < l->n; n++) {
		int32_t acc = 0;
		for (uint32_t k = 0; k < l->k; k++)
			acc += (int4 ? w4_val(n, k) : w_val(n, k)) * x_val(k);
		s_ref[n] = acc;
	}
}

static int8_t sat8(int32_t v)
{
	return v > 127 ? 127 : (v < -128 ? -128 : (int8_t)v);
}

static uint32_t compare32(const int32_t *out, uint32_t n)
{
	uint32_t bad = 0;
	for (uint32_t i = 0; i < n; i++)
		if (out[i] != s_ref[i])
			bad++;
	return bad;
}

/* int8 outputs: within 1 LSB of the truncated or rounded reference */
static uint32_t compare8(const int8_t *out, uint32_t n, uint32_t shift)
{
	uint32_t bad = 0;
	for (uint32_t i = 0; i < n; i++) {
		int32_t d = out[i] - sat8(s_ref[i] >> shift);
		if (d > 1 || d < -1)
			bad++;
	}
	return bad;
}

static void writeback(const void *p, uint32_t bytes)
{
	for (uint32_t a = (uint32_t)p & ~31u; a < (uint32_t)p + bytes; a += 32)
		__asm__ volatile("dhwb %0, 0" ::"r"(a) : "memory");
	__asm__ volatile("dsync" ::: "memory");
}

/* ---- HiFi4 kernels ------------------------------------------------------
 *
 * out[n] = sum_k W[n][k] * x[k]. AE_L8X4F_IP loads 4 int8 weights as 16-bit
 * values << 8; AE_MULAAAAQ16 adds 4 products into a 64-bit accumulator. Two
 * rows at a time share each activation load. K must be a multiple of 4, the
 * rows 4-byte aligned, x 8-byte aligned.
 */
#if defined(__clang__) || defined(__XCC__)
static void matvec_hifi4(const int8_t *w, const int16_t *x, int32_t *out, uint32_t n, uint32_t k)
{
	uint32_t row = 0;

	for (; row + 1 < n; row += 2) {
		const signed char *w0 = (const signed char *)w + row * k;
		const signed char *w1 = w0 + k;
		const ae_int16x4 *px = (const ae_int16x4 *)x;
		ae_int64 a0 = AE_ZERO64(), a1 = AE_ZERO64();

		for (uint32_t i = 0; i < k; i += 4) {
			ae_f16x4 wa, wb;
			ae_int16x4 xv;

			AE_L8X4F_IP(wa, w0, 4);
			AE_L8X4F_IP(wb, w1, 4);
			AE_L16X4_IP(xv, px, 8);
			AE_MULAAAAQ16(a0, (ae_int16x4)wa, xv);
			AE_MULAAAAQ16(a1, (ae_int16x4)wb, xv);
		}
		out[row] = AE_MOVAD32_L(AE_MOVINT32X2_FROMINT64(AE_SRAI64(a0, 8)));
		out[row + 1] = AE_MOVAD32_L(AE_MOVINT32X2_FROMINT64(AE_SRAI64(a1, 8)));
	}
	if (row < n) {
		const signed char *w0 = (const signed char *)w + row * k;
		const ae_int16x4 *px = (const ae_int16x4 *)x;
		ae_int64 a0 = AE_ZERO64();

		for (uint32_t i = 0; i < k; i += 4) {
			ae_f16x4 wa;
			ae_int16x4 xv;

			AE_L8X4F_IP(wa, w0, 4);
			AE_L16X4_IP(xv, px, 8);
			AE_MULAAAAQ16(a0, (ae_int16x4)wa, xv);
		}
		out[row] = AE_MOVAD32_L(AE_MOVINT32X2_FROMINT64(AE_SRAI64(a0, 8)));
	}
}
#else
/* GCC: the same kernel in inline assembly (GCC has no HiFi4 intrinsics).
   The AE_DR registers it uses are clobbers: GCC keeps floats there too. */
static void matvec_hifi4(const int8_t *w, const int16_t *x, int32_t *out, uint32_t n, uint32_t k)
{
	uint32_t row = 0;

	for (; row + 1 < n; row += 2) {
		const int8_t *w0 = w + row * k, *w1 = w0 + k;
		const int16_t *px = x;
		int32_t r0, r1;

		__asm__ volatile(
			"ae_movi aed0, 0\n\tae_movi aed1, 0\n\t"
			"loopnez %[cnt], 1f\n\t"
			"ae_l8x4f.ip aed2, %[w0], 4\n\t"
			"ae_l8x4f.ip aed3, %[w1], 4\n\t"
			"ae_l16x4.ip aed4, %[px], 8\n\t"
			"ae_mulaaaaq16 aed0, aed2, aed4\n\t"
			"ae_mulaaaaq16 aed1, aed3, aed4\n"
			"1:\n\t"
			"ae_srai64 aed0, aed0, 8\n\tae_srai64 aed1, aed1, 8\n\t"
			"ae_movad32.l %[r0], aed0\n\tae_movad32.l %[r1], aed1"
			: [r0] "=a"(r0), [r1] "=a"(r1), [w0] "+a"(w0), [w1] "+a"(w1), [px] "+a"(px)
			: [cnt] "a"(k / 4)
			: "memory", "aed0", "aed1", "aed2", "aed3", "aed4");
		out[row] = r0;
		out[row + 1] = r1;
	}
	if (row < n) {
		const int8_t *w0 = w + row * k;
		const int16_t *px = x;
		int32_t r0;

		__asm__ volatile(
			"ae_movi aed0, 0\n\t"
			"loopnez %[cnt], 1f\n\t"
			"ae_l8x4f.ip aed2, %[w0], 4\n\t"
			"ae_l16x4.ip aed4, %[px], 8\n\t"
			"ae_mulaaaaq16 aed0, aed2, aed4\n"
			"1:\n\t"
			"ae_srai64 aed0, aed0, 8\n\t"
			"ae_movad32.l %[r0], aed0"
			: [r0] "=a"(r0), [w0] "+a"(w0), [px] "+a"(px)
			: [cnt] "a"(k / 4)
			: "memory", "aed0", "aed2", "aed4");
		out[row] = r0;
	}
}
#endif

static void matvec_c_int8(const int8_t *w, const int8_t *x, int32_t *out, uint32_t n, uint32_t k)
{
	for (uint32_t row = 0; row < n; row++) {
		int32_t acc = 0;
		for (uint32_t i = 0; i < k; i++)
			acc += w[row * k + i] * x[i];
		out[row] = acc;
	}
}

static void matvec_c_float(const float *w, const float *x, float *out, uint32_t n, uint32_t k)
{
	for (uint32_t row = 0; row < n; row++) {
		float acc = 0;
		for (uint32_t i = 0; i < k; i++)
			acc += w[row * k + i] * x[i];
		out[row] = acc;
	}
}

/* ---- timing harness ----------------------------------------------------- */

#define TIME_RUNS(first, min, ret, call)			\
	do {							\
		(min) = UINT32_MAX;				\
		for (int run_ = 0; run_ < RUNS; run_++) {	\
			uint32_t t0_ = ccount();		\
			(ret) = (call);				\
			uint32_t dt_ = ccount() - t0_;		\
			if (run_ == 0)				\
				(first) = dt_;			\
			if (dt_ < (min))			\
				(min) = dt_;			\
		}						\
	} while (0)

static int32_t hifi4_call(const int8_t *w, const struct layer *l)
{
	matvec_hifi4(w, DRAM1_X16, DRAM1_OUT32, l->n, l->k);
	return 0;
}

static int32_t c_int8_call(const struct layer *l)
{
	matvec_c_int8(DRAM1_WEIGHTS, DRAM1_X8, DRAM1_OUT32, l->n, l->k);
	return 0;
}

static int32_t c_float_call(const struct layer *l)
{
	matvec_c_float((const float *)DRAM1_WEIGHTS, DRAM1_XF, (float *)DRAM1_OUT32, l->n, l->k);
	return 0;
}

/* Pack int4 weights, two per byte, low nibble first (a guess at the q7q3
 * layout; the bad count says whether it is right). Orientation B (K x N). */
static void fill_weights4(int8_t *w, const struct layer *l)
{
	memset(w, 0, (l->n * l->k + 1) / 2);
	for (uint32_t k = 0; k < l->k; k++)
		for (uint32_t n = 0; n < l->n; n++) {
			uint32_t i = k * l->n + n;
			uint8_t v = (uint8_t)w4_val(n, k) & 0xF;
			w[i / 2] |= (int8_t)(i & 1 ? v << 4 : v);
		}
}

static void bench_layer(uint32_t li)
{
	const struct layer *l = &s_layers[li];
	uint32_t first = 0, min = 0, bad;
	int32_t ret = 0;

	reference(l, 0);

	/* NPU, orientation A: W (N x K) * x (K x 1) */
	progress(T_NPU_A32, li);
	fill_weights(DRAM1_WEIGHTS, l, 0);
	memset(DRAM1_OUT32, 0x55, l->n * 4);
	TIME_RUNS(first, min, ret, luna_mat_mul_q7_int32(DRAM1_WEIGHTS, DRAM1_X8, DRAM1_OUT32, l->n, l->k, 1, 0));
	record(T_NPU_A32, li, l->n, l->k, first, min, ret, compare32(DRAM1_OUT32, l->n), l->n);

	progress(T_NPU_A8, li);
	memset(DRAM1_OUT8, 0x55, l->n);
	TIME_RUNS(first, min, ret, luna_mat_mul_q7_int8(DRAM1_WEIGHTS, DRAM1_X8, DRAM1_OUT8, l->n, l->k, 1, 8));
	record(T_NPU_A8, li, l->n, l->k, first, min, ret, compare8(DRAM1_OUT8, l->n, 8), l->n);

	/* HiFi4 and plain C, same row-major weights */
	progress(T_HIFI4, li);
	memset(DRAM1_OUT32, 0x55, l->n * 4);
	TIME_RUNS(first, min, ret, hifi4_call(DRAM1_WEIGHTS, l));
	record(T_HIFI4, li, l->n, l->k, first, min, ret, compare32(DRAM1_OUT32, l->n), l->n);

	progress(T_HIFI4_PSRAM, li);
	memcpy(s_psram_weights, DRAM1_WEIGHTS, l->n * l->k);
	memset(DRAM1_OUT32, 0x55, l->n * 4);
	TIME_RUNS(first, min, ret, hifi4_call(s_psram_weights, l));
	record(T_HIFI4_PSRAM, li, l->n, l->k, first, min, ret, compare32(DRAM1_OUT32, l->n), l->n);

	progress(T_C_INT8, li);
	memset(DRAM1_OUT32, 0x55, l->n * 4);
	TIME_RUNS(first, min, ret, c_int8_call(l));
	record(T_C_INT8, li, l->n, l->k, first, min, ret, compare32(DRAM1_OUT32, l->n), l->n);

	if (4u * l->n * l->k <= WEIGHT_BYTES) {
		progress(T_C_FLOAT, li);
		float *wf = (float *)DRAM1_WEIGHTS;
		for (uint32_t n = 0; n < l->n; n++)
			for (uint32_t k = 0; k < l->k; k++)
				wf[n * l->k + k] = w_val(n, k);
		TIME_RUNS(first, min, ret, c_float_call(l));
		bad = 0;
		for (uint32_t n = 0; n < l->n; n++)
			if ((int32_t)((float *)DRAM1_OUT32)[n] != s_ref[n])
				bad++;
		record(T_C_FLOAT, li, l->n, l->k, first, min, ret, bad, l->n);
	}

	/* NPU, orientation B: x (1 x K) * W^T (K x N) */
	progress(T_NPU_B32, li);
	fill_weights(DRAM1_WEIGHTS, l, 1);
	memset(DRAM1_OUT32, 0x55, l->n * 4);
	TIME_RUNS(first, min, ret, luna_mat_mul_q7_int32(DRAM1_X8, DRAM1_WEIGHTS, DRAM1_OUT32, 1, l->k, l->n, 0));
	record(T_NPU_B32, li, l->n, l->k, first, min, ret, compare32(DRAM1_OUT32, l->n), l->n);

	progress(T_NPU_B8, li);
	memset(DRAM1_OUT8, 0x55, l->n);
	TIME_RUNS(first, min, ret, luna_mat_mul_q7_int8(DRAM1_X8, DRAM1_WEIGHTS, DRAM1_OUT8, 1, l->k, l->n, 8));
	record(T_NPU_B8, li, l->n, l->k, first, min, ret, compare8(DRAM1_OUT8, l->n, 8), l->n);

	/* NPU, int4 weights (q7q3), orientation B; skip odd shapes */
	if ((l->n & 1) == 0) {
		progress(T_NPU_B4, li);
		reference(l, 1);
		fill_weights4(DRAM1_WEIGHTS, l);
		memset(DRAM1_OUT8, 0x55, l->n);
		TIME_RUNS(first, min, ret, luna_mat_mul_q7q3_int8(DRAM1_X8, DRAM1_WEIGHTS, DRAM1_OUT8, 1, l->k, l->n, 4));
		record(T_NPU_B4, li, l->n, l->k, first, min, ret, compare8(DRAM1_OUT8, l->n, 4), l->n);
	}
}

/* ---- whole subframe ------------------------------------------------------
 *
 * All 13 layers back to back with one shared weight buffer (all of the
 * network's int8 weights would not fit in Data RAM 1 next to the test buffers; the
 * timing doesn't depend on the values). */
static int32_t subframe_npu_a(void)
{
	int32_t ret = 0;
	for (uint32_t i = 0; i < NLAYERS; i++)
		ret |= luna_mat_mul_q7_int32(DRAM1_WEIGHTS, DRAM1_X8, DRAM1_OUT32,
					     s_layers[i].n, s_layers[i].k, 1, 0);
	return ret;
}

static int32_t subframe_npu_b(void)
{
	int32_t ret = 0;
	for (uint32_t i = 0; i < NLAYERS; i++)
		ret |= luna_mat_mul_q7_int32(DRAM1_X8, DRAM1_WEIGHTS, DRAM1_OUT32,
					     1, s_layers[i].k, s_layers[i].n, 0);
	return ret;
}

static int32_t subframe_hifi4(const int8_t *w)
{
	for (uint32_t i = 0; i < NLAYERS; i++)
		matvec_hifi4(w, DRAM1_X16, DRAM1_OUT32, s_layers[i].n, s_layers[i].k);
	return 0;
}

int main(void)
{
	uint32_t first = 0, min = 0, macs = 0;
	int32_t ret = 0;

	c62_diag0(0xBE000000u);
	for (int i = 0; i < 4 + MAX_RECS * 8; i++)
		RESULTS[i] = 0;
	RESULTS[0] = RESULTS_MAGIC;

	/* As in the vendor CP startup: NPU clock on, NPU out of reset */
	__HAL_CRM_NPU_CLK_ENABLE();
	if (IP_SYSCTRL->REG_SW_RESET_NPU.all)
		IP_SYSCTRL->REG_SW_RESET_NPU.all = 0;
	RESULTS[1] = CRM_GetCpFreq();
	RESULTS[2] = CRM_GetNpuFreq();
	luna_init();

	for (uint32_t k = 0; k < 1024; k++) {
		DRAM1_X8[k] = x_val(k);
		DRAM1_X16[k] = x_val(k);
		DRAM1_XF[k] = x_val(k);
	}

	/* Fixed cost of one NPU call */
	progress(T_NPU_OVERHEAD, 0);
	TIME_RUNS(first, min, ret, luna_mat_mul_q7_int32(DRAM1_X8, DRAM1_X8, DRAM1_OUT32, 1, 4, 1, 0));
	record(T_NPU_OVERHEAD, 0, 1, 4, first, min, ret, 0, 0);

	for (uint32_t i = 0; i < NLAYERS; i++)
		bench_layer(i);

	for (uint32_t i = 0; i < NLAYERS; i++)
		macs += s_layers[i].n * s_layers[i].k;

	/* Whole subframe; N = total MACs, K = layers */
	progress(T_SUB_NPU_A32, 0);
	memset(DRAM1_WEIGHTS, 1, WEIGHT_BYTES);
	TIME_RUNS(first, min, ret, subframe_npu_a());
	record(T_SUB_NPU_A32, 0, macs, NLAYERS, first, min, ret, 0, 0);

	progress(T_SUB_NPU_B32, 0);
	TIME_RUNS(first, min, ret, subframe_npu_b());
	record(T_SUB_NPU_B32, 0, macs, NLAYERS, first, min, ret, 0, 0);

	progress(T_SUB_HIFI4, 0);
	TIME_RUNS(first, min, ret, subframe_hifi4(DRAM1_WEIGHTS));
	record(T_SUB_HIFI4, 0, macs, NLAYERS, first, min, ret, 0, 0);

	/* PSRAM: the subframe's weights are bigger than the cache; use a buffer
	 * as large as all of them would be, one layer after the other. */
	progress(T_SUB_HIFI4_PSRAM, 0);
	memset(s_psram_weights, 1, sizeof(s_psram_weights));
	TIME_RUNS(first, min, ret, ({
		const int8_t *w = s_psram_weights;
		for (uint32_t i = 0; i < NLAYERS; i++) {
			uint32_t bytes = s_layers[i].n * s_layers[i].k;
			if (w + bytes > s_psram_weights + sizeof(s_psram_weights))
				w = s_psram_weights;
			matvec_hifi4(w, DRAM1_X16, DRAM1_OUT32, s_layers[i].n, s_layers[i].k);
			w += (bytes + 63) & ~63u;
		}
		0;
	}));
	record(T_SUB_HIFI4_PSRAM, 0, macs, NLAYERS, first, min, ret, 0, 0);

	/* Wrong results above 64 KB of weights: an address limit or a size
	 * limit per call? (a) a small matrix far from NPU address 0; (b) gru1
	 * as 4 calls of 120 x 432 (52 KB each), reaching up to 207 KB. */
	{
		const struct layer *l = &s_layers[5];	/* 128 x 128 */
		int8_t *w = DRAM1_WEIGHTS + 0x30000;
		progress(T_NPU_OFFSET_A32, 5);
		reference(l, 0);
		fill_weights(w, l, 0);
		memset(DRAM1_OUT32, 0x55, l->n * 4);
		TIME_RUNS(first, min, ret, luna_mat_mul_q7_int32(w, DRAM1_X8, DRAM1_OUT32, l->n, l->k, 1, 0));
		record(T_NPU_OFFSET_A32, 5, l->n, l->k, first, min, ret, compare32(DRAM1_OUT32, l->n), l->n);

		l = &s_layers[2];			/* 480 x 432 */
		progress(T_NPU_SPLIT_A32, 2);
		reference(l, 0);
		fill_weights(DRAM1_WEIGHTS, l, 0);
		memset(DRAM1_OUT32, 0x55, l->n * 4);
		TIME_RUNS(first, min, ret, ({
			int32_t r_ = 0;
			for (uint32_t b = 0; b < 4; b++)
				r_ |= luna_mat_mul_q7_int32(DRAM1_WEIGHTS + b * 120 * l->k, DRAM1_X8,
							    DRAM1_OUT32 + b * 120, 120, l->k, 1, 0);
			r_;
		}));
		record(T_NPU_SPLIT_A32, 2, l->n, l->k, first, min, ret, compare32(DRAM1_OUT32, l->n), l->n);
	}

	/* Last, because it may hang the NPU: can it read weights from PSRAM?
	 * (libluna adds 0xA0200000, so PSRAM 0x60000000 becomes NPU 0x00200000.) */
	{
		const struct layer *l = &s_layers[5];	/* 128 x 128 */
		progress(T_NPU_PSRAM_A32, 5);
		reference(l, 0);
		fill_weights(s_psram_weights, l, 0);
		writeback(s_psram_weights, l->n * l->k);
		memset(DRAM1_OUT32, 0x55, l->n * 4);
		uint32_t t0 = ccount();
		ret = luna_mat_mul_q7_int32(s_psram_weights, DRAM1_X8, DRAM1_OUT32, l->n, l->k, 1, 0);
		first = ccount() - t0;
		record(T_NPU_PSRAM_A32, 5, l->n, l->k, first, first, ret,
		       compare32(DRAM1_OUT32, l->n), l->n);
	}

	c62_diag0(0x900D0000u | s_nrecs);
	for (;;)
		;
	return 0;
}
