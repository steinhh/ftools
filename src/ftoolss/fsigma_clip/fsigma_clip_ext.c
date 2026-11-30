#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <numpy/arrayobject.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define FSIGMA_CLIP_AVX2 1
#define FSIGMA_CLIP_AVX2_TARGET __attribute__((target("avx2")))
static int fsigma_clip_avx2_available = 0;
#else
#define FSIGMA_CLIP_AVX2 0
#define FSIGMA_CLIP_AVX2_TARGET
#endif
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#define FSIGMA_CLIP_TIMING 1
#if FSIGMA_CLIP_TIMING
#ifdef __APPLE__
#include <mach/mach_time.h>
#else
#include <time.h>
#endif
#endif

#include "../sorting/sorting.c"

#define LANES 8
#ifndef FSIGMA_CLIP_SLIDING_NEON
#define FSIGMA_CLIP_SLIDING_NEON 0
#endif

#if FSIGMA_CLIP_TIMING
enum timing_operation
{
  TIME_CLIP_TOTAL,
  TIME_INPUT_CONVERSION,
  TIME_OUTPUT_COPY,
  TIME_SAMPLE_COLLECTION,
  TIME_SIGMA,
  TIME_MEDIAN,
  TIME_PIXEL_THRESHOLDS,
  TIME_LANE_SUM,
  TIME_LANE_VARIANCE,
  TIME_LANE_THRESHOLDS,
  TIME_CANDIDATE_GENERATION,
  TIME_MASK_APPLICATION,
  TIME_FILL_CACHE,
  TIME_FILL_MEDIAN_RECOMPUTE,
  TIME_FILL_WRITES,
  TIME_OPERATION_COUNT
};

typedef struct
{
  uint64_t ticks;
  unsigned long long calls;
} operation_timing;

static operation_timing operation_timings[TIME_OPERATION_COUNT];
static int timing_enabled = 0;
#ifdef __APPLE__
static double timing_seconds_per_tick = 1e-9;

static uint64_t timing_now(void)
{
  return mach_absolute_time();
}
#else
static double timing_seconds_per_tick = 1.0 / CLOCKS_PER_SEC;

static uint64_t timing_now(void)
{
  clock_t tick = clock();
  return tick < 0 ? 0 : (uint64_t)tick;
}
#endif

static const char *timing_names[TIME_OPERATION_COUNT] = {
    "clip_total",
    "input_conversion",
    "output_copy",
    "sample_collection",
    "sigma",
    "median_sort",
    "pixel_thresholds",
    "lane_sum",
    "lane_variance",
    "lane_thresholds",
    "candidate_generation",
    "mask_application",
    "fill_cache",
    "fill_median_recompute",
    "fill_writes"};

#define TIMER_START(name)                   \
  uint64_t timer_start_##name = 0;          \
  int timer_active_##name = timing_enabled; \
  if (timer_active_##name)                  \
  timer_start_##name = timing_now()
#define TIMER_STOP(name, operation)           \
  do                                          \
  {                                           \
    if (timer_active_##name)                  \
    {                                         \
      uint64_t timer_end = timing_now();      \
      if (timer_end >= timer_start_##name)    \
      {                                       \
        operation_timings[operation].ticks += \
            timer_end - timer_start_##name;   \
        operation_timings[operation].calls++; \
      }                                       \
    }                                         \
  } while (0)
#else
#define TIMER_START(name) ((void)0)
#define TIMER_STOP(name, operation) ((void)0)
#endif

static int validate_window(Py_ssize_t xsize, Py_ssize_t ysize)
{
  if (xsize <= 0 || xsize % 2 == 0 || ysize <= 0 || ysize % 2 == 0)
  {
    PyErr_SetString(PyExc_ValueError, "window sizes must be positive odd integers");
    return -1;
  }
  return 0;
}

static int get_array_size(PyArrayObject *input, Py_ssize_t xsize, Py_ssize_t ysize,
                          npy_intp *height, npy_intp *width, npy_intp *max_neighbors)
{
  if (PyArray_NDIM(input) != 2)
  {
    PyErr_SetString(PyExc_ValueError, "input_array must be 2-dimensional");
    return -1;
  }
  if (validate_window(xsize, ysize) != 0)
  {
    return -1;
  }

  *height = PyArray_DIM(input, 0);
  *width = PyArray_DIM(input, 1);
  npy_intp rows = *height < ysize ? *height : ysize;
  npy_intp columns = *width < xsize ? *width : xsize;
  *max_neighbors = rows * columns;
  if (*max_neighbors > INT_MAX)
  {
    PyErr_SetString(PyExc_OverflowError, "neighborhood is too large to sort");
    return -1;
  }
  return 0;
}

static npy_intp collect_samples(const double *image, npy_intp height, npy_intp width,
                                npy_intp y, npy_intp x, Py_ssize_t xsize,
                                Py_ssize_t ysize, int exclude_center, double *samples)
{
  TIMER_START(sample_collection);
  npy_intp yhalf = ysize / 2;
  npy_intp xhalf = xsize / 2;
  npy_intp ystart = y > yhalf ? y - yhalf : 0;
  npy_intp xstart = x > xhalf ? x - xhalf : 0;
  npy_intp yremaining = height - 1 - y;
  npy_intp xremaining = width - 1 - x;
  npy_intp yend = yhalf > yremaining ? height - 1 : y + yhalf;
  npy_intp xend = xhalf > xremaining ? width - 1 : x + xhalf;
  npy_intp count = 0;

  for (npy_intp ny = ystart; ny <= yend; ny++)
  {
    for (npy_intp nx = xstart; nx <= xend; nx++)
    {
      if (exclude_center && ny == y && nx == x)
      {
        continue;
      }
      double value = image[ny * width + nx];
      if (!isnan(value))
      {
        samples[count++] = value;
      }
    }
  }
  TIMER_STOP(sample_collection, TIME_SAMPLE_COLLECTION);
  return count;
}

static double compute_sigma(const double *samples, npy_intp count)
{
  TIMER_START(sigma);
  if (count == 0)
  {
    TIMER_STOP(sigma, TIME_SIGMA);
    return 0.0;
  }

  double sum = 0.0;
  for (npy_intp i = 0; i < count; i++)
  {
    sum += samples[i];
  }
  double mean = sum / (double)count;

  double squared_sum = 0.0;
  for (npy_intp i = 0; i < count; i++)
  {
    double delta = samples[i] - mean;
    squared_sum += delta * delta;
  }
  double result = sqrt(squared_sum / (double)count);
  TIMER_STOP(sigma, TIME_SIGMA);
  return result;
}

static double compute_median(double *samples, npy_intp count, double center)
{
  TIMER_START(median);
  if (count == 0)
  {
    TIMER_STOP(median, TIME_MEDIAN);
    return isnan(center) ? NAN : center;
  }

  sort_doubles(samples, (int)count);
  if (count % 2 == 0)
  {
    double result = (samples[count / 2 - 1] + samples[count / 2]) / 2.0;
    TIMER_STOP(median, TIME_MEDIAN);
    return result;
  }
  double result = samples[count / 2];
  TIMER_STOP(median, TIME_MEDIAN);
  return result;
}

static void record_result(const double *image, npy_intp height, npy_intp width,
                          npy_intp y, npy_intp x, Py_ssize_t xsize,
                          Py_ssize_t ysize, int exclude_center,
                          double upper_threshold, double lower_threshold,
                          npy_intp count, npy_intp upper_count,
                          npy_intp lower_count, int need_medians,
                          npy_bool *mask_data, double *median_data,
                          double *samples, int samples_ready)
{
  npy_intp index = y * width + x;
  double center = image[index];
  int upper_tie = count > 0 && count % 2 == 0 && upper_count == count / 2;
  int lower_tie = count > 0 && count % 2 == 0 && lower_count == count / 2;
  int hit = (!upper_tie && upper_count > count / 2) ||
            (!lower_tie && lower_count > count / 2);
  int median_ready = 0;
  double median = NAN;

  if (upper_tie || lower_tie)
  {
    if (!samples_ready)
    {
      count = collect_samples(image, height, width, y, x, xsize, ysize,
                              exclude_center, samples);
    }
    median = compute_median(samples, count, center);
    median_ready = 1;
    double difference = center - median;
    if (upper_tie && difference > upper_threshold)
    {
      hit = 1;
    }
    if (lower_tie && difference < lower_threshold)
    {
      hit = 1;
    }
  }

  mask_data[index] = hit;
  if (need_medians && (isnan(center) || hit))
  {
    if (!median_ready)
    {
      if (!samples_ready)
      {
        count = collect_samples(image, height, width, y, x, xsize, ysize,
                                exclude_center, samples);
      }
      median = compute_median(samples, count, center);
    }
    median_data[index] = median;
  }
}

static void process_pixel(const double *image, npy_intp height, npy_intp width,
                          npy_intp y, npy_intp x, Py_ssize_t xsize,
                          Py_ssize_t ysize, double sigma_lower,
                          double sigma_upper, int exclude_center,
                          int need_medians, npy_bool *mask_data,
                          double *median_data, double *samples)
{
  npy_intp count = collect_samples(image, height, width, y, x, xsize, ysize,
                                   exclude_center, samples);
  double stddev = compute_sigma(samples, count);
  double upper_threshold = sigma_upper * stddev;
  double lower_threshold = -sigma_lower * stddev;
  npy_intp upper_count = 0;
  npy_intp lower_count = 0;
  double center = image[y * width + x];

  TIMER_START(pixel_thresholds);
  for (npy_intp i = 0; i < count; i++)
  {
    double difference = center - samples[i];
    upper_count += difference > upper_threshold;
    lower_count += difference < lower_threshold;
  }
  TIMER_STOP(pixel_thresholds, TIME_PIXEL_THRESHOLDS);

  record_result(image, height, width, y, x, xsize, ysize, exclude_center,
                upper_threshold, lower_threshold, count, upper_count,
                lower_count, need_medians, mask_data, median_data, samples, 1);
}

#if defined(__aarch64__) && defined(__ARM_NEON) && FSIGMA_CLIP_SLIDING_NEON
static void load_horizontal_triplets(const double *row,
                                     float64x2_t left[4],
                                     float64x2_t middle[4],
                                     float64x2_t right[4])
{
  float64x2_t pairs[5];
  for (int pair = 0; pair < 5; pair++)
  {
    pairs[pair] = vld1q_f64(row + pair * 2);
  }
  for (int pair = 0; pair < 4; pair++)
  {
    left[pair] = pairs[pair];
    middle[pair] = vextq_f64(pairs[pair], pairs[pair + 1], 1);
    right[pair] = pairs[pair + 1];
  }
}

static uint64x2_t finite_mask_neon(float64x2_t values)
{
  return vreinterpretq_u64_f64(
      vcleq_f64(vabsq_f64(values), vdupq_n_f64(DBL_MAX)));
}

static int process_lanes_3x3_neon(const double *image, npy_intp height,
                                  npy_intp width, npy_intp y, npy_intp x,
                                  double sigma_lower, double sigma_upper,
                                  int exclude_center, int need_medians,
                                  npy_bool *mask_data, double *median_data,
                                  double *samples)
{
  const npy_intp count = 9 - (exclude_center != 0);
  double sums[LANES] = {0.0};
  double means[LANES] = {0.0};
  double squared_sums[LANES] = {0.0};
  double stddevs[LANES] = {0.0};
  double upper_thresholds[LANES] = {0.0};
  double lower_thresholds[LANES] = {0.0};
  int valid[LANES];
  uint64x2_t finite_masks[4];
  float64x2_t sum_vectors[4];

  for (int pair = 0; pair < 4; pair++)
  {
    finite_masks[pair] = vdupq_n_u64(UINT64_MAX);
    sum_vectors[pair] = vdupq_n_f64(0.0);
  }

  TIMER_START(lane_sum);
  for (npy_intp dy = -1; dy <= 1; dy++)
  {
    float64x2_t left[4], middle[4], right[4];
    const double *row = image + (y + dy) * width + x - 1;
    load_horizontal_triplets(row, left, middle, right);
    for (int pair = 0; pair < 4; pair++)
    {
      sum_vectors[pair] = vaddq_f64(sum_vectors[pair], left[pair]);
      finite_masks[pair] = vandq_u64(finite_masks[pair], finite_mask_neon(left[pair]));
      if (!(exclude_center && dy == 0))
      {
        sum_vectors[pair] = vaddq_f64(sum_vectors[pair], middle[pair]);
        finite_masks[pair] = vandq_u64(finite_masks[pair], finite_mask_neon(middle[pair]));
      }
      sum_vectors[pair] = vaddq_f64(sum_vectors[pair], right[pair]);
      finite_masks[pair] = vandq_u64(finite_masks[pair], finite_mask_neon(right[pair]));
    }
  }

  uint64_t finite_flags[LANES];
  for (int pair = 0; pair < 4; pair++)
  {
    vst1q_f64(sums + pair * 2, sum_vectors[pair]);
    vst1q_u64(finite_flags + pair * 2, finite_masks[pair]);
  }
  TIMER_STOP(lane_sum, TIME_LANE_SUM);

  for (int lane = 0; lane < LANES; lane++)
  {
    valid[lane] = finite_flags[lane] != 0 && isfinite(sums[lane]);
    if (valid[lane])
    {
      means[lane] = sums[lane] / (double)count;
    }
  }

  float64x2_t mean_vectors[4];
  float64x2_t variance_vectors[4];
  for (int pair = 0; pair < 4; pair++)
  {
    mean_vectors[pair] = vld1q_f64(means + pair * 2);
    variance_vectors[pair] = vdupq_n_f64(0.0);
  }

  TIMER_START(lane_variance);
  for (npy_intp dy = -1; dy <= 1; dy++)
  {
    float64x2_t left[4], middle[4], right[4];
    const double *row = image + (y + dy) * width + x - 1;
    load_horizontal_triplets(row, left, middle, right);
    for (int pair = 0; pair < 4; pair++)
    {
      float64x2_t delta = vsubq_f64(left[pair], mean_vectors[pair]);
      variance_vectors[pair] = vaddq_f64(variance_vectors[pair], vmulq_f64(delta, delta));
      if (!(exclude_center && dy == 0))
      {
        delta = vsubq_f64(middle[pair], mean_vectors[pair]);
        variance_vectors[pair] = vaddq_f64(variance_vectors[pair], vmulq_f64(delta, delta));
      }
      delta = vsubq_f64(right[pair], mean_vectors[pair]);
      variance_vectors[pair] = vaddq_f64(variance_vectors[pair], vmulq_f64(delta, delta));
    }
  }
  for (int pair = 0; pair < 4; pair++)
  {
    vst1q_f64(squared_sums + pair * 2, variance_vectors[pair]);
  }
  TIMER_STOP(lane_variance, TIME_LANE_VARIANCE);

  for (int lane = 0; lane < LANES; lane++)
  {
    if (valid[lane])
    {
      stddevs[lane] = sqrt(squared_sums[lane] / (double)count);
      if (!isfinite(stddevs[lane]))
      {
        valid[lane] = 0;
      }
      else
      {
        upper_thresholds[lane] = sigma_upper * stddevs[lane];
        lower_thresholds[lane] = -sigma_lower * stddevs[lane];
      }
    }
  }

  float64x2_t centers[4];
  float64x2_t upper_limits[4];
  float64x2_t lower_limits[4];
  uint64x2_t upper_counts[4];
  uint64x2_t lower_counts[4];
  for (int pair = 0; pair < 4; pair++)
  {
    centers[pair] = vld1q_f64(image + y * width + x + pair * 2);
    upper_limits[pair] = vld1q_f64(upper_thresholds + pair * 2);
    lower_limits[pair] = vld1q_f64(lower_thresholds + pair * 2);
    upper_counts[pair] = vdupq_n_u64(0);
    lower_counts[pair] = vdupq_n_u64(0);
  }

  TIMER_START(lane_thresholds);
  for (npy_intp dy = -1; dy <= 1; dy++)
  {
    float64x2_t left[4], middle[4], right[4];
    const double *row = image + (y + dy) * width + x - 1;
    load_horizontal_triplets(row, left, middle, right);
    for (int pair = 0; pair < 4; pair++)
    {
      float64x2_t difference = vsubq_f64(centers[pair], left[pair]);
      uint64x2_t greater = vreinterpretq_u64_f64(
          vcgtq_f64(difference, upper_limits[pair]));
      uint64x2_t less = vreinterpretq_u64_f64(
          vcltq_f64(difference, lower_limits[pair]));
      upper_counts[pair] = vaddq_u64(upper_counts[pair], vshrq_n_u64(greater, 63));
      lower_counts[pair] = vaddq_u64(lower_counts[pair], vshrq_n_u64(less, 63));

      if (!(exclude_center && dy == 0))
      {
        difference = vsubq_f64(centers[pair], middle[pair]);
        greater = vreinterpretq_u64_f64(
            vcgtq_f64(difference, upper_limits[pair]));
        less = vreinterpretq_u64_f64(
            vcltq_f64(difference, lower_limits[pair]));
        upper_counts[pair] = vaddq_u64(upper_counts[pair], vshrq_n_u64(greater, 63));
        lower_counts[pair] = vaddq_u64(lower_counts[pair], vshrq_n_u64(less, 63));
      }

      difference = vsubq_f64(centers[pair], right[pair]);
      greater = vreinterpretq_u64_f64(
          vcgtq_f64(difference, upper_limits[pair]));
      less = vreinterpretq_u64_f64(
          vcltq_f64(difference, lower_limits[pair]));
      upper_counts[pair] = vaddq_u64(upper_counts[pair], vshrq_n_u64(greater, 63));
      lower_counts[pair] = vaddq_u64(lower_counts[pair], vshrq_n_u64(less, 63));
    }
  }

  npy_intp upper_counts_scalar[LANES];
  npy_intp lower_counts_scalar[LANES];
  uint64_t count_pair[2];
  for (int pair = 0; pair < 4; pair++)
  {
    vst1q_u64(count_pair, upper_counts[pair]);
    upper_counts_scalar[pair * 2] = (npy_intp)count_pair[0];
    upper_counts_scalar[pair * 2 + 1] = (npy_intp)count_pair[1];
    vst1q_u64(count_pair, lower_counts[pair]);
    lower_counts_scalar[pair * 2] = (npy_intp)count_pair[0];
    lower_counts_scalar[pair * 2 + 1] = (npy_intp)count_pair[1];
  }
  TIMER_STOP(lane_thresholds, TIME_LANE_THRESHOLDS);

  for (int lane = 0; lane < LANES; lane++)
  {
    npy_intp pixel_x = x + lane;
    if (!valid[lane])
    {
      process_pixel(image, height, width, y, pixel_x, 3, 3,
                    sigma_lower, sigma_upper, exclude_center, need_medians,
                    mask_data, median_data, samples);
    }
    else
    {
      record_result(image, height, width, y, pixel_x, 3, 3, exclude_center,
                    upper_thresholds[lane], lower_thresholds[lane], count,
                    upper_counts_scalar[lane], lower_counts_scalar[lane],
                    need_medians, mask_data, median_data, samples, 0);
    }
  }
  return 1;
}
#endif

#if FSIGMA_CLIP_AVX2
FSIGMA_CLIP_AVX2_TARGET
static int process_lanes_avx2(const double *image, npy_intp height,
                              npy_intp width, npy_intp y, npy_intp x,
                              Py_ssize_t xsize, Py_ssize_t ysize,
                              double sigma_lower, double sigma_upper,
                              int exclude_center, int need_medians,
                              npy_bool *mask_data, double *median_data,
                              double *samples)
{
  const npy_intp count =
      (npy_intp)xsize * (npy_intp)ysize - (exclude_center != 0);
  if (count <= 0)
  {
    return 0;
  }

  double sums[LANES] = {0.0};
  double means[LANES] = {0.0};
  double squared_sums[LANES] = {0.0};
  double stddevs[LANES] = {0.0};
  double upper_thresholds[LANES] = {0.0};
  double lower_thresholds[LANES] = {0.0};
  int valid[LANES] = {0};
  __m256d sum_vectors[2] = {_mm256_setzero_pd(), _mm256_setzero_pd()};
  __m256d finite_masks[2] = {
      _mm256_castsi256_pd(_mm256_set1_epi64x(-1)),
      _mm256_castsi256_pd(_mm256_set1_epi64x(-1))};
  const __m256d sign_mask = _mm256_set1_pd(-0.0);
  const __m256d finite_limit = _mm256_set1_pd(DBL_MAX);
  const npy_intp yhalf = ysize / 2;
  const npy_intp xhalf = xsize / 2;

  TIMER_START(lane_sum);
  for (npy_intp dy = -yhalf; dy <= yhalf; dy++)
  {
    for (npy_intp dx = -xhalf; dx <= xhalf; dx++)
    {
      if (exclude_center && dy == 0 && dx == 0)
      {
        continue;
      }
      const double *row = image + (y + dy) * width + x + dx;
      for (int vector = 0; vector < 2; vector++)
      {
        __m256d values = _mm256_loadu_pd(row + vector * 4);
        sum_vectors[vector] = _mm256_add_pd(sum_vectors[vector], values);
        __m256d absolute_values = _mm256_andnot_pd(sign_mask, values);
        __m256d finite =
            _mm256_cmp_pd(absolute_values, finite_limit, _CMP_LE_OQ);
        finite_masks[vector] =
            _mm256_and_pd(finite_masks[vector], finite);
      }
    }
  }
  for (int vector = 0; vector < 2; vector++)
  {
    _mm256_storeu_pd(sums + vector * 4, sum_vectors[vector]);
    int finite_lanes = _mm256_movemask_pd(finite_masks[vector]);
    for (int lane = 0; lane < 4; lane++)
    {
      npy_intp index = vector * 4 + lane;
      valid[index] = (finite_lanes & (1 << lane)) != 0 &&
                     isfinite(sums[index]);
      if (valid[index])
      {
        means[index] = sums[index] / (double)count;
      }
    }
  }
  TIMER_STOP(lane_sum, TIME_LANE_SUM);

  __m256d mean_vectors[2] = {
      _mm256_loadu_pd(means), _mm256_loadu_pd(means + 4)};
  __m256d variance_vectors[2] = {
      _mm256_setzero_pd(), _mm256_setzero_pd()};
  TIMER_START(lane_variance);
  for (npy_intp dy = -yhalf; dy <= yhalf; dy++)
  {
    for (npy_intp dx = -xhalf; dx <= xhalf; dx++)
    {
      if (exclude_center && dy == 0 && dx == 0)
      {
        continue;
      }
      const double *row = image + (y + dy) * width + x + dx;
      for (int vector = 0; vector < 2; vector++)
      {
        __m256d delta =
            _mm256_sub_pd(_mm256_loadu_pd(row + vector * 4),
                          mean_vectors[vector]);
        __m256d squared = _mm256_mul_pd(delta, delta);
        variance_vectors[vector] =
            _mm256_add_pd(variance_vectors[vector], squared);
      }
    }
  }
  _mm256_storeu_pd(squared_sums, variance_vectors[0]);
  _mm256_storeu_pd(squared_sums + 4, variance_vectors[1]);
  TIMER_STOP(lane_variance, TIME_LANE_VARIANCE);

  for (int lane = 0; lane < LANES; lane++)
  {
    if (valid[lane])
    {
      stddevs[lane] = sqrt(squared_sums[lane] / (double)count);
      if (!isfinite(stddevs[lane]))
      {
        valid[lane] = 0;
      }
      else
      {
        upper_thresholds[lane] = sigma_upper * stddevs[lane];
        lower_thresholds[lane] = -sigma_lower * stddevs[lane];
      }
    }
  }

  __m256d centers[2] = {
      _mm256_loadu_pd(image + y * width + x),
      _mm256_loadu_pd(image + y * width + x + 4)};
  __m256d upper_limits[2] = {
      _mm256_loadu_pd(upper_thresholds),
      _mm256_loadu_pd(upper_thresholds + 4)};
  __m256d lower_limits[2] = {
      _mm256_loadu_pd(lower_thresholds),
      _mm256_loadu_pd(lower_thresholds + 4)};
  __m256i upper_counts[2] = {
      _mm256_setzero_si256(), _mm256_setzero_si256()};
  __m256i lower_counts[2] = {
      _mm256_setzero_si256(), _mm256_setzero_si256()};
  const __m256i one = _mm256_set1_epi64x(1);

  TIMER_START(lane_thresholds);
  for (npy_intp dy = -yhalf; dy <= yhalf; dy++)
  {
    for (npy_intp dx = -xhalf; dx <= xhalf; dx++)
    {
      if (exclude_center && dy == 0 && dx == 0)
      {
        continue;
      }
      const double *row = image + (y + dy) * width + x + dx;
      for (int vector = 0; vector < 2; vector++)
      {
        __m256d difference =
            _mm256_sub_pd(centers[vector],
                          _mm256_loadu_pd(row + vector * 4));
        __m256d greater =
            _mm256_cmp_pd(difference, upper_limits[vector], _CMP_GT_OQ);
        __m256d less =
            _mm256_cmp_pd(difference, lower_limits[vector], _CMP_LT_OQ);
        upper_counts[vector] = _mm256_add_epi64(
            upper_counts[vector],
            _mm256_and_si256(_mm256_castpd_si256(greater), one));
        lower_counts[vector] = _mm256_add_epi64(
            lower_counts[vector], _mm256_and_si256(_mm256_castpd_si256(less), one));
      }
    }
  }

  uint64_t upper_count_values[LANES];
  uint64_t lower_count_values[LANES];
  _mm256_storeu_si256((__m256i *)upper_count_values, upper_counts[0]);
  _mm256_storeu_si256((__m256i *)(upper_count_values + 4), upper_counts[1]);
  _mm256_storeu_si256((__m256i *)lower_count_values, lower_counts[0]);
  _mm256_storeu_si256((__m256i *)(lower_count_values + 4), lower_counts[1]);
  TIMER_STOP(lane_thresholds, TIME_LANE_THRESHOLDS);

  for (int lane = 0; lane < LANES; lane++)
  {
    npy_intp pixel_x = x + lane;
    if (!valid[lane])
    {
      process_pixel(image, height, width, y, pixel_x, xsize, ysize,
                    sigma_lower, sigma_upper, exclude_center, need_medians,
                    mask_data, median_data, samples);
    }
    else
    {
      record_result(image, height, width, y, pixel_x, xsize, ysize,
                    exclude_center, upper_thresholds[lane],
                    lower_thresholds[lane], count,
                    (npy_intp)upper_count_values[lane],
                    (npy_intp)lower_count_values[lane], need_medians,
                    mask_data, median_data, samples, 0);
    }
  }
  return 1;
}
#endif

static int process_lanes(const double *image, npy_intp height, npy_intp width,
                         npy_intp y, npy_intp x, Py_ssize_t xsize,
                         Py_ssize_t ysize, double sigma_lower,
                         double sigma_upper, int exclude_center,
                         int need_medians, npy_bool *mask_data,
                         double *median_data, double *samples)
{
#if FSIGMA_CLIP_AVX2
  if (fsigma_clip_avx2_available)
  {
    return process_lanes_avx2(image, height, width, y, x, xsize, ysize,
                              sigma_lower, sigma_upper, exclude_center,
                              need_medians, mask_data, median_data, samples);
  }
#endif
#if defined(__aarch64__) && defined(__ARM_NEON) && FSIGMA_CLIP_SLIDING_NEON
  if (xsize == 3 && ysize == 3)
  {
    return process_lanes_3x3_neon(image, height, width, y, x,
                                  sigma_lower, sigma_upper, exclude_center,
                                  need_medians, mask_data, median_data, samples);
  }
#endif
  npy_intp count = (npy_intp)xsize * (npy_intp)ysize - (exclude_center != 0);
  if (count <= 0)
  {
    return 0;
  }

  double sums[LANES] = {0.0};
  double means[LANES] = {0.0};
  double squared_sums[LANES] = {0.0};
  double stddevs[LANES];
  double upper_thresholds[LANES] = {0.0};
  double lower_thresholds[LANES] = {0.0};
  double centers[LANES];
  int valid[LANES];
  for (int lane = 0; lane < LANES; lane++)
  {
    valid[lane] = 1;
    centers[lane] = image[y * width + x + lane];
  }

  npy_intp yhalf = ysize / 2;
  npy_intp xhalf = xsize / 2;
  TIMER_START(lane_sum);
#if defined(__aarch64__) && defined(__ARM_NEON)
  float64x2_t sums01 = vdupq_n_f64(0.0);
  float64x2_t sums23 = vdupq_n_f64(0.0);
  float64x2_t sums45 = vdupq_n_f64(0.0);
  float64x2_t sums67 = vdupq_n_f64(0.0);
  float64x2_t finite_limit = vdupq_n_f64(DBL_MAX);
  uint64x2_t finite01 = vdupq_n_u64(UINT64_MAX);
  uint64x2_t finite23 = vdupq_n_u64(UINT64_MAX);
  uint64x2_t finite45 = vdupq_n_u64(UINT64_MAX);
  uint64x2_t finite67 = vdupq_n_u64(UINT64_MAX);
  for (npy_intp dy = -yhalf; dy <= yhalf; dy++)
  {
    for (npy_intp dx = -xhalf; dx <= xhalf; dx++)
    {
      if (exclude_center && dy == 0 && dx == 0)
      {
        continue;
      }
      const double *row = image + (y + dy) * width + x + dx;
      float64x2_t value01 = vld1q_f64(row);
      float64x2_t value23 = vld1q_f64(row + 2);
      float64x2_t value45 = vld1q_f64(row + 4);
      float64x2_t value67 = vld1q_f64(row + 6);
      sums01 = vaddq_f64(sums01, value01);
      sums23 = vaddq_f64(sums23, value23);
      sums45 = vaddq_f64(sums45, value45);
      sums67 = vaddq_f64(sums67, value67);
      finite01 = vandq_u64(finite01, vreinterpretq_u64_f64(
                                         vcleq_f64(vabsq_f64(value01), finite_limit)));
      finite23 = vandq_u64(finite23, vreinterpretq_u64_f64(
                                         vcleq_f64(vabsq_f64(value23), finite_limit)));
      finite45 = vandq_u64(finite45, vreinterpretq_u64_f64(
                                         vcleq_f64(vabsq_f64(value45), finite_limit)));
      finite67 = vandq_u64(finite67, vreinterpretq_u64_f64(
                                         vcleq_f64(vabsq_f64(value67), finite_limit)));
    }
  }
  vst1q_f64(sums, sums01);
  vst1q_f64(sums + 2, sums23);
  vst1q_f64(sums + 4, sums45);
  vst1q_f64(sums + 6, sums67);
  uint64_t finite_flags[LANES];
  vst1q_u64(finite_flags, finite01);
  vst1q_u64(finite_flags + 2, finite23);
  vst1q_u64(finite_flags + 4, finite45);
  vst1q_u64(finite_flags + 6, finite67);
  for (int lane = 0; lane < LANES; lane++)
  {
    if (finite_flags[lane] == 0)
    {
      valid[lane] = 0;
    }
  }
#else
  for (npy_intp dy = -yhalf; dy <= yhalf; dy++)
  {
    for (npy_intp dx = -xhalf; dx <= xhalf; dx++)
    {
      if (exclude_center && dy == 0 && dx == 0)
      {
        continue;
      }
      const double *row = image + (y + dy) * width + x + dx;
      for (int lane = 0; lane < LANES; lane++)
      {
        double value = row[lane];
        if (!isfinite(value))
        {
          valid[lane] = 0;
        }
        sums[lane] += value;
      }
    }
  }
#endif
  TIMER_STOP(lane_sum, TIME_LANE_SUM);

  for (int lane = 0; lane < LANES; lane++)
  {
    if (!isfinite(sums[lane]))
    {
      valid[lane] = 0;
    }
    if (valid[lane])
    {
      means[lane] = sums[lane] / (double)count;
    }
  }

  TIMER_START(lane_variance);
#if defined(__aarch64__) && defined(__ARM_NEON)
  float64x2_t means01 = vld1q_f64(means);
  float64x2_t means23 = vld1q_f64(means + 2);
  float64x2_t means45 = vld1q_f64(means + 4);
  float64x2_t means67 = vld1q_f64(means + 6);
  float64x2_t squares01 = vdupq_n_f64(0.0);
  float64x2_t squares23 = vdupq_n_f64(0.0);
  float64x2_t squares45 = vdupq_n_f64(0.0);
  float64x2_t squares67 = vdupq_n_f64(0.0);
  for (npy_intp dy = -yhalf; dy <= yhalf; dy++)
  {
    for (npy_intp dx = -xhalf; dx <= xhalf; dx++)
    {
      if (exclude_center && dy == 0 && dx == 0)
      {
        continue;
      }
      const double *row = image + (y + dy) * width + x + dx;
      float64x2_t delta01 = vsubq_f64(vld1q_f64(row), means01);
      float64x2_t delta23 = vsubq_f64(vld1q_f64(row + 2), means23);
      float64x2_t delta45 = vsubq_f64(vld1q_f64(row + 4), means45);
      float64x2_t delta67 = vsubq_f64(vld1q_f64(row + 6), means67);
      squares01 = vaddq_f64(squares01, vmulq_f64(delta01, delta01));
      squares23 = vaddq_f64(squares23, vmulq_f64(delta23, delta23));
      squares45 = vaddq_f64(squares45, vmulq_f64(delta45, delta45));
      squares67 = vaddq_f64(squares67, vmulq_f64(delta67, delta67));
    }
  }
  vst1q_f64(squared_sums, squares01);
  vst1q_f64(squared_sums + 2, squares23);
  vst1q_f64(squared_sums + 4, squares45);
  vst1q_f64(squared_sums + 6, squares67);
#else
  for (npy_intp dy = -yhalf; dy <= yhalf; dy++)
  {
    for (npy_intp dx = -xhalf; dx <= xhalf; dx++)
    {
      if (exclude_center && dy == 0 && dx == 0)
      {
        continue;
      }
      const double *row = image + (y + dy) * width + x + dx;
      for (int lane = 0; lane < LANES; lane++)
      {
        double delta = row[lane] - means[lane];
        squared_sums[lane] += delta * delta;
      }
    }
  }
#endif
  TIMER_STOP(lane_variance, TIME_LANE_VARIANCE);

  for (int lane = 0; lane < LANES; lane++)
  {
    if (valid[lane])
    {
      stddevs[lane] = sqrt(squared_sums[lane] / (double)count);
      if (!isfinite(stddevs[lane]))
      {
        valid[lane] = 0;
      }
      else
      {
        upper_thresholds[lane] = sigma_upper * stddevs[lane];
        lower_thresholds[lane] = -sigma_lower * stddevs[lane];
      }
    }
  }

  npy_intp upper_counts[LANES] = {0};
  npy_intp lower_counts[LANES] = {0};
  TIMER_START(lane_thresholds);
#if defined(__aarch64__) && defined(__ARM_NEON)
  float64x2_t centers01 = vld1q_f64(centers);
  float64x2_t centers23 = vld1q_f64(centers + 2);
  float64x2_t centers45 = vld1q_f64(centers + 4);
  float64x2_t centers67 = vld1q_f64(centers + 6);
  float64x2_t upper01 = vld1q_f64(upper_thresholds);
  float64x2_t upper23 = vld1q_f64(upper_thresholds + 2);
  float64x2_t upper45 = vld1q_f64(upper_thresholds + 4);
  float64x2_t upper67 = vld1q_f64(upper_thresholds + 6);
  float64x2_t lower01 = vld1q_f64(lower_thresholds);
  float64x2_t lower23 = vld1q_f64(lower_thresholds + 2);
  float64x2_t lower45 = vld1q_f64(lower_thresholds + 4);
  float64x2_t lower67 = vld1q_f64(lower_thresholds + 6);
  uint64x2_t upper_counts01 = vdupq_n_u64(0);
  uint64x2_t upper_counts23 = vdupq_n_u64(0);
  uint64x2_t upper_counts45 = vdupq_n_u64(0);
  uint64x2_t upper_counts67 = vdupq_n_u64(0);
  uint64x2_t lower_counts01 = vdupq_n_u64(0);
  uint64x2_t lower_counts23 = vdupq_n_u64(0);
  uint64x2_t lower_counts45 = vdupq_n_u64(0);
  uint64x2_t lower_counts67 = vdupq_n_u64(0);
  for (npy_intp dy = -yhalf; dy <= yhalf; dy++)
  {
    for (npy_intp dx = -xhalf; dx <= xhalf; dx++)
    {
      if (exclude_center && dy == 0 && dx == 0)
      {
        continue;
      }
      const double *row = image + (y + dy) * width + x + dx;
      float64x2_t difference01 = vsubq_f64(centers01, vld1q_f64(row));
      float64x2_t difference23 = vsubq_f64(centers23, vld1q_f64(row + 2));
      float64x2_t difference45 = vsubq_f64(centers45, vld1q_f64(row + 4));
      float64x2_t difference67 = vsubq_f64(centers67, vld1q_f64(row + 6));
      upper_counts01 = vaddq_u64(upper_counts01, vshrq_n_u64(
                                                     vreinterpretq_u64_f64(vcgtq_f64(difference01, upper01)), 63));
      upper_counts23 = vaddq_u64(upper_counts23, vshrq_n_u64(
                                                     vreinterpretq_u64_f64(vcgtq_f64(difference23, upper23)), 63));
      upper_counts45 = vaddq_u64(upper_counts45, vshrq_n_u64(
                                                     vreinterpretq_u64_f64(vcgtq_f64(difference45, upper45)), 63));
      upper_counts67 = vaddq_u64(upper_counts67, vshrq_n_u64(
                                                     vreinterpretq_u64_f64(vcgtq_f64(difference67, upper67)), 63));
      lower_counts01 = vaddq_u64(lower_counts01, vshrq_n_u64(
                                                     vreinterpretq_u64_f64(vcltq_f64(difference01, lower01)), 63));
      lower_counts23 = vaddq_u64(lower_counts23, vshrq_n_u64(
                                                     vreinterpretq_u64_f64(vcltq_f64(difference23, lower23)), 63));
      lower_counts45 = vaddq_u64(lower_counts45, vshrq_n_u64(
                                                     vreinterpretq_u64_f64(vcltq_f64(difference45, lower45)), 63));
      lower_counts67 = vaddq_u64(lower_counts67, vshrq_n_u64(
                                                     vreinterpretq_u64_f64(vcltq_f64(difference67, lower67)), 63));
    }
  }
  uint64_t upper_count_values[LANES];
  uint64_t lower_count_values[LANES];
  vst1q_u64(upper_count_values, upper_counts01);
  vst1q_u64(upper_count_values + 2, upper_counts23);
  vst1q_u64(upper_count_values + 4, upper_counts45);
  vst1q_u64(upper_count_values + 6, upper_counts67);
  vst1q_u64(lower_count_values, lower_counts01);
  vst1q_u64(lower_count_values + 2, lower_counts23);
  vst1q_u64(lower_count_values + 4, lower_counts45);
  vst1q_u64(lower_count_values + 6, lower_counts67);
  for (int lane = 0; lane < LANES; lane++)
  {
    upper_counts[lane] = (npy_intp)upper_count_values[lane];
    lower_counts[lane] = (npy_intp)lower_count_values[lane];
  }
#else
  for (npy_intp dy = -yhalf; dy <= yhalf; dy++)
  {
    for (npy_intp dx = -xhalf; dx <= xhalf; dx++)
    {
      if (exclude_center && dy == 0 && dx == 0)
      {
        continue;
      }
      const double *row = image + (y + dy) * width + x + dx;
      for (int lane = 0; lane < LANES; lane++)
      {
        double difference = centers[lane] - row[lane];
        upper_counts[lane] += difference > upper_thresholds[lane];
        lower_counts[lane] += difference < lower_thresholds[lane];
      }
    }
  }
#endif
  TIMER_STOP(lane_thresholds, TIME_LANE_THRESHOLDS);

  for (int lane = 0; lane < LANES; lane++)
  {
    npy_intp pixel_x = x + lane;
    if (!valid[lane])
    {
      process_pixel(image, height, width, y, pixel_x, xsize, ysize,
                    sigma_lower, sigma_upper, exclude_center, need_medians,
                    mask_data, median_data, samples);
    }
    else
    {
      record_result(image, height, width, y, pixel_x, xsize, ysize,
                    exclude_center, upper_thresholds[lane],
                    lower_thresholds[lane], count,
                    upper_counts[lane], lower_counts[lane], need_medians,
                    mask_data, median_data, samples, 0);
    }
  }
  return 1;
}

static PyArrayObject *as_float64_input(PyArrayObject *input)
{
  TIMER_START(input_conversion);
  PyArrayObject *result = (PyArrayObject *)PyArray_FROM_OTF(
      (PyObject *)input, NPY_DOUBLE, NPY_ARRAY_IN_ARRAY);
  TIMER_STOP(input_conversion, TIME_INPUT_CONVERSION);
  return result;
}

static PyObject *clip_pass(PyObject *self, PyObject *args)
{
  PyArrayObject *input_arg;
  PyObject *candidate_arg;
  Py_ssize_t xsize, ysize;
  double sigma_lower, sigma_upper;
  int exclude_center, need_medians;
  if (!PyArg_ParseTuple(args, "O!nnddipO", &PyArray_Type, &input_arg, &xsize,
                        &ysize, &sigma_lower, &sigma_upper, &exclude_center,
                        &need_medians, &candidate_arg))
  {
    return NULL;
  }

  PyArrayObject *input = as_float64_input(input_arg);
  if (input == NULL)
  {
    return NULL;
  }

  PyArrayObject *candidate_indices = NULL;
  if (candidate_arg != Py_None)
  {
    candidate_indices = (PyArrayObject *)PyArray_FROM_OTF(
        candidate_arg, NPY_INTP, NPY_ARRAY_IN_ARRAY);
    if (candidate_indices == NULL)
    {
      Py_DECREF(input);
      return NULL;
    }
    if (PyArray_NDIM(candidate_indices) != 1)
    {
      PyErr_SetString(PyExc_ValueError, "candidate indices must be one-dimensional");
      Py_DECREF(candidate_indices);
      Py_DECREF(input);
      return NULL;
    }
  }

  npy_intp height, width, max_neighbors;
  if (get_array_size(input, xsize, ysize, &height, &width, &max_neighbors) != 0)
  {
    Py_XDECREF(candidate_indices);
    Py_DECREF(input);
    return NULL;
  }

  npy_intp dimensions[2] = {height, width};
  PyArrayObject *mask = (PyArrayObject *)PyArray_SimpleNew(2, dimensions, NPY_BOOL);
  PyArrayObject *medians = need_medians
                               ? (PyArrayObject *)PyArray_SimpleNew(2, dimensions, NPY_DOUBLE)
                               : NULL;
  if (mask == NULL || (need_medians && medians == NULL))
  {
    Py_XDECREF(mask);
    Py_XDECREF(medians);
    Py_XDECREF(candidate_indices);
    Py_DECREF(input);
    return NULL;
  }

  size_t allocation_count = max_neighbors > 0 ? (size_t)max_neighbors : 1;
  double *samples = (double *)malloc(allocation_count * sizeof(double));
  if (samples == NULL)
  {
    Py_DECREF(mask);
    Py_XDECREF(medians);
    Py_XDECREF(candidate_indices);
    Py_DECREF(input);
    PyErr_NoMemory();
    return NULL;
  }

  const double *image = (const double *)PyArray_DATA(input);
  npy_bool *mask_data = (npy_bool *)PyArray_DATA(mask);
  double *median_data = need_medians ? (double *)PyArray_DATA(medians) : NULL;
  memset(mask_data, 0, (size_t)PyArray_NBYTES(mask));
  if (candidate_indices == NULL)
  {
    npy_intp yhalf = ysize / 2;
    npy_intp xhalf = xsize / 2;
    for (npy_intp y = 0; y < height; y++)
    {
      int complete_rows = y >= yhalf && yhalf <= height - 1 - y;
      npy_intp x = 0;
      while (x < width)
      {
        if (complete_rows && x >= xhalf && xhalf <= width - x &&
            LANES <= width - x - xhalf &&
            process_lanes(image, height, width, y, x, xsize, ysize,
                          sigma_lower, sigma_upper, exclude_center,
                          need_medians, mask_data, median_data, samples))
        {
          x += LANES;
        }
        else
        {
          process_pixel(image, height, width, y, x, xsize, ysize,
                        sigma_lower, sigma_upper, exclude_center, need_medians,
                        mask_data, median_data, samples);
          x++;
        }
      }
    }
  }
  else
  {
    const npy_intp *indices = (const npy_intp *)PyArray_DATA(candidate_indices);
    npy_intp image_size = height * width;
    npy_intp index_count = PyArray_SIZE(candidate_indices);
    for (npy_intp i = 0; i < index_count; i++)
    {
      npy_intp index = indices[i];
      if (index < 0 || index >= image_size)
      {
        PyErr_SetString(PyExc_ValueError, "candidate index is outside the input image");
        free(samples);
        Py_DECREF(mask);
        Py_XDECREF(medians);
        Py_DECREF(candidate_indices);
        Py_DECREF(input);
        return NULL;
      }
      process_pixel(image, height, width, index / width, index % width,
                    xsize, ysize, sigma_lower, sigma_upper, exclude_center,
                    need_medians, mask_data, median_data, samples);
    }
  }

  free(samples);
  Py_XDECREF(candidate_indices);
  Py_DECREF(input);
  PyObject *result = PyTuple_New(2);
  if (result == NULL)
  {
    Py_DECREF(mask);
    Py_XDECREF(medians);
    return NULL;
  }
  PyTuple_SET_ITEM(result, 0, (PyObject *)mask);
  if (need_medians)
  {
    PyTuple_SET_ITEM(result, 1, (PyObject *)medians);
  }
  else
  {
    Py_INCREF(Py_None);
    PyTuple_SET_ITEM(result, 1, Py_None);
  }
  return result;
}

static PyObject *median_map(PyObject *self, PyObject *args)
{
  PyArrayObject *input_arg;
  Py_ssize_t xsize, ysize;
  int exclude_center;
  if (!PyArg_ParseTuple(args, "O!nni", &PyArray_Type, &input_arg, &xsize,
                        &ysize, &exclude_center))
  {
    return NULL;
  }

  PyArrayObject *input = as_float64_input(input_arg);
  if (input == NULL)
  {
    return NULL;
  }

  npy_intp height, width, max_neighbors;
  if (get_array_size(input, xsize, ysize, &height, &width, &max_neighbors) != 0)
  {
    Py_DECREF(input);
    return NULL;
  }

  npy_intp dimensions[2] = {height, width};
  PyArrayObject *medians = (PyArrayObject *)PyArray_SimpleNew(2, dimensions, NPY_DOUBLE);
  if (medians == NULL)
  {
    Py_DECREF(input);
    return NULL;
  }

  size_t allocation_count = max_neighbors > 0 ? (size_t)max_neighbors : 1;
  double *samples = (double *)malloc(allocation_count * sizeof(double));
  if (samples == NULL)
  {
    Py_DECREF(medians);
    Py_DECREF(input);
    PyErr_NoMemory();
    return NULL;
  }

  const double *image = (const double *)PyArray_DATA(input);
  double *median_data = (double *)PyArray_DATA(medians);
  for (npy_intp y = 0; y < height; y++)
  {
    for (npy_intp x = 0; x < width; x++)
    {
      npy_intp index = y * width + x;
      npy_intp count = collect_samples(image, height, width, y, x, xsize, ysize,
                                       exclude_center, samples);
      median_data[index] = compute_median(samples, count, image[index]);
    }
  }

  free(samples);
  Py_DECREF(input);
  return (PyObject *)medians;
}

static int set_output_value(PyArrayObject *output, npy_intp index,
                            double value, double *image)
{
  char *location = (char *)PyArray_DATA(output) +
                   index * PyArray_ITEMSIZE(output);
  PyObject *scalar = PyFloat_FromDouble(value);
  if (scalar == NULL)
  {
    return -1;
  }
  int result = PyArray_SETITEM(output, location, scalar);
  Py_DECREF(scalar);
  if (result != 0)
  {
    return -1;
  }

  PyObject *stored = PyArray_GETITEM(output, location);
  if (stored == NULL)
  {
    return -1;
  }
  image[index] = PyFloat_AsDouble(stored);
  Py_DECREF(stored);
  return PyErr_Occurred() ? -1 : 0;
}

static PyObject *clip_image(PyObject *self, PyObject *args)
{
  PyArrayObject *input_arg;
  Py_ssize_t xsize, ysize;
  double sigma_lower, sigma_upper, maxiters;
  int exclude_center, fill;
  if (!PyArg_ParseTuple(args, "O!nndddip", &PyArray_Type, &input_arg, &xsize,
                        &ysize, &sigma_lower, &sigma_upper, &maxiters,
                        &exclude_center, &fill))
  {
    return NULL;
  }

  TIMER_START(clip_total);
  PyArrayObject *input = as_float64_input(input_arg);
  if (input == NULL)
  {
    return NULL;
  }

  npy_intp height, width, max_neighbors;
  if (get_array_size(input, xsize, ysize, &height, &width, &max_neighbors) != 0)
  {
    Py_DECREF(input);
    return NULL;
  }

  TIMER_START(output_copy);
  PyArrayObject *output = (PyArrayObject *)PyArray_NewCopy(input_arg, NPY_CORDER);
  TIMER_STOP(output_copy, TIME_OUTPUT_COPY);
  if (output == NULL)
  {
    Py_DECREF(input);
    return NULL;
  }

  npy_intp image_size = height * width;
  size_t pixel_slots = image_size > 0 ? (size_t)image_size : 1;
  size_t sample_slots = max_neighbors > 0 ? (size_t)max_neighbors : 1;
  npy_intp candidate_count = -1;
  int completed_pass = 0;
  double *image = (double *)malloc(pixel_slots * sizeof(double));
  double *samples = (double *)malloc(sample_slots * sizeof(double));
  double *median_cache = fill ? (double *)malloc(pixel_slots * sizeof(double)) : NULL;
  double *fill_medians = fill ? (double *)malloc(pixel_slots * sizeof(double)) : NULL;
  npy_bool *mask = (npy_bool *)calloc(pixel_slots, sizeof(npy_bool));
  npy_bool *candidate_flags = (npy_bool *)calloc(pixel_slots, sizeof(npy_bool));
  npy_intp *candidates = (npy_intp *)malloc(pixel_slots * sizeof(npy_intp));
  npy_intp *hits = (npy_intp *)malloc(pixel_slots * sizeof(npy_intp));
  if (image == NULL || samples == NULL ||
      (fill && (median_cache == NULL || fill_medians == NULL)) ||
      mask == NULL || candidate_flags == NULL || candidates == NULL || hits == NULL)
  {
    PyErr_NoMemory();
    goto error;
  }

  memcpy(image, PyArray_DATA(input), (size_t)image_size * sizeof(double));

  if (PyTypeNum_ISINTEGER(PyArray_TYPE(output)) && maxiters > 0.0)
  {
    PyErr_SetString(PyExc_ValueError, "cannot convert float NaN to integer");
    goto error;
  }

  for (npy_intp iteration = 0; (double)iteration < maxiters; iteration++)
  {
    memset(mask, 0, (size_t)image_size * sizeof(npy_bool));
    if (candidate_count < 0)
    {
      npy_intp yhalf = ysize / 2;
      npy_intp xhalf = xsize / 2;
      for (npy_intp y = 0; y < height; y++)
      {
        int complete_rows = y >= yhalf && yhalf <= height - 1 - y;
        npy_intp x = 0;
        while (x < width)
        {
          if (complete_rows && x >= xhalf && xhalf <= width - x &&
              LANES <= width - x - xhalf &&
              process_lanes(image, height, width, y, x, xsize, ysize,
                            sigma_lower, sigma_upper, exclude_center, fill,
                            mask, median_cache, samples))
          {
            x += LANES;
          }
          else
          {
            process_pixel(image, height, width, y, x, xsize, ysize,
                          sigma_lower, sigma_upper, exclude_center, fill,
                          mask, median_cache, samples);
            x++;
          }
        }
      }
    }
    else
    {
      for (npy_intp i = 0; i < candidate_count; i++)
      {
        npy_intp index = candidates[i];
        process_pixel(image, height, width, index / width, index % width,
                      xsize, ysize, sigma_lower, sigma_upper, exclude_center,
                      fill, mask, median_cache, samples);
      }
    }
    completed_pass = 1;

    npy_intp hit_count = 0;
    for (npy_intp i = 0; i < image_size; i++)
    {
      if (mask[i])
      {
        hits[hit_count++] = i;
      }
    }
    if (hit_count == 0)
    {
      break;
    }

    TIMER_START(mask_application);
    for (npy_intp i = 0; i < hit_count; i++)
    {
      if (set_output_value(output, hits[i], NAN, image) != 0)
      {
        goto error;
      }
    }
    TIMER_STOP(mask_application, TIME_MASK_APPLICATION);

    if ((double)(iteration + 1) >= maxiters)
    {
      continue;
    }

    TIMER_START(candidate_generation);
    memset(candidate_flags, 0, (size_t)image_size * sizeof(npy_bool));
    npy_intp yhalf = ysize / 2;
    npy_intp xhalf = xsize / 2;
    for (npy_intp i = 0; i < hit_count; i++)
    {
      npy_intp y = hits[i] / width;
      npy_intp x = hits[i] % width;
      npy_intp ystart = y > yhalf ? y - yhalf : 0;
      npy_intp xstart = x > xhalf ? x - xhalf : 0;
      npy_intp yremaining = height - 1 - y;
      npy_intp xremaining = width - 1 - x;
      npy_intp yend = yhalf > yremaining ? height - 1 : y + yhalf;
      npy_intp xend = xhalf > xremaining ? width - 1 : x + xhalf;
      for (npy_intp cy = ystart; cy <= yend; cy++)
      {
        for (npy_intp cx = xstart; cx <= xend; cx++)
        {
          candidate_flags[cy * width + cx] = 1;
        }
      }
    }

    candidate_count = 0;
    for (npy_intp i = 0; i < image_size; i++)
    {
      if (candidate_flags[i])
      {
        candidates[candidate_count++] = i;
      }
    }
    TIMER_STOP(candidate_generation, TIME_CANDIDATE_GENERATION);
    npy_intp footprint =
        (height < ysize ? height : ysize) * (width < xsize ? width : xsize);
    if (candidate_count * footprint >= image_size)
    {
      candidate_count = -1;
    }
  }

  if (fill)
  {
    if (!completed_pass)
    {
      PyErr_SetString(PyExc_UnboundLocalError,
                      "local variable 'median' referenced before assignment");
      goto error;
    }

    int has_nan = 0;
    TIMER_START(fill_cache);
    for (npy_intp i = 0; i < image_size; i++)
    {
      if (isnan(image[i]))
      {
        if (set_output_value(output, i, median_cache[i], image) != 0)
        {
          goto error;
        }
        has_nan |= isnan(image[i]);
      }
    }
    TIMER_STOP(fill_cache, TIME_FILL_CACHE);

    while (has_nan)
    {
      has_nan = 0;
      TIMER_START(fill_median_recompute);
      for (npy_intp y = 0; y < height; y++)
      {
        for (npy_intp x = 0; x < width; x++)
        {
          npy_intp index = y * width + x;
          npy_intp count = collect_samples(image, height, width, y, x,
                                           xsize, ysize, exclude_center, samples);
          fill_medians[index] = compute_median(samples, count, image[index]);
        }
      }
      TIMER_STOP(fill_median_recompute, TIME_FILL_MEDIAN_RECOMPUTE);
      TIMER_START(fill_writes);
      for (npy_intp i = 0; i < image_size; i++)
      {
        if (isnan(image[i]))
        {
          if (set_output_value(output, i, fill_medians[i], image) != 0)
          {
            goto error;
          }
          has_nan |= isnan(image[i]);
        }
      }
      TIMER_STOP(fill_writes, TIME_FILL_WRITES);
    }
  }

  TIMER_STOP(clip_total, TIME_CLIP_TOTAL);
  free(image);
  free(samples);
  free(median_cache);
  free(fill_medians);
  free(mask);
  free(candidate_flags);
  free(candidates);
  free(hits);
  Py_DECREF(input);
  return (PyObject *)output;

error:
  free(image);
  free(samples);
  free(median_cache);
  free(fill_medians);
  free(mask);
  free(candidate_flags);
  free(candidates);
  free(hits);
  Py_XDECREF(output);
  Py_DECREF(input);
  return NULL;
}

#if FSIGMA_CLIP_TIMING
static PyObject *reset_timings(PyObject *self, PyObject *args)
{
  memset(operation_timings, 0, sizeof(operation_timings));
#ifdef __APPLE__
  mach_timebase_info_data_t timebase;
  if (mach_timebase_info(&timebase) == KERN_SUCCESS)
  {
    timing_seconds_per_tick = 1e-9 * (double)timebase.numer / (double)timebase.denom;
  }
#endif
  timing_enabled = 1;
  Py_INCREF(Py_None);
  return Py_None;
}

static PyObject *get_timings(PyObject *self, PyObject *args)
{
  timing_enabled = 0;
  PyObject *result = PyDict_New();
  if (result == NULL)
  {
    return NULL;
  }
  for (int i = 0; i < TIME_OPERATION_COUNT; i++)
  {
    double seconds = (double)operation_timings[i].ticks * timing_seconds_per_tick;
    PyObject *value = Py_BuildValue("(dK)", seconds,
                                    operation_timings[i].calls);
    if (value == NULL || PyDict_SetItemString(result, timing_names[i], value) != 0)
    {
      Py_XDECREF(value);
      Py_DECREF(result);
      return NULL;
    }
    Py_DECREF(value);
  }
  return result;
}
#endif

static PyMethodDef methods[] = {
    {"clip_pass", clip_pass, METH_VARARGS, NULL},
    {"median_map", median_map, METH_VARARGS, NULL},
    {"clip_image", clip_image, METH_VARARGS, NULL},
#if FSIGMA_CLIP_TIMING
    {"reset_timings", reset_timings, METH_NOARGS, NULL},
    {"get_timings", get_timings, METH_NOARGS, NULL},
#endif
    {NULL, NULL, 0, NULL}};

static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT,
    "fsigma_clip_ext",
    NULL,
    -1,
    methods};

PyMODINIT_FUNC PyInit_fsigma_clip_ext(void)
{
  import_array();
#if FSIGMA_CLIP_AVX2
  __builtin_cpu_init();
  fsigma_clip_avx2_available = __builtin_cpu_supports("avx2");
#endif
  return PyModule_Create(&module);
}