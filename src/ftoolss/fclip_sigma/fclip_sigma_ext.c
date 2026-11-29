#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <numpy/arrayobject.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#define FCLIP_SIGMA_TIMING 1
#if FCLIP_SIGMA_TIMING
#ifdef __APPLE__
#include <mach/mach_time.h>
#else
#include <time.h>
#endif
#endif

#include "../sorting/sorting.c"

#define LANES 8

#if FCLIP_SIGMA_TIMING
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

static int process_lanes(const double *image, npy_intp height, npy_intp width,
                         npy_intp y, npy_intp x, Py_ssize_t xsize,
                         Py_ssize_t ysize, double sigma_lower,
                         double sigma_upper, int exclude_center,
                         int need_medians, npy_bool *mask_data,
                         double *median_data, double *samples)
{
  npy_intp count = (npy_intp)xsize * (npy_intp)ysize - (exclude_center != 0);
  if (count <= 0)
  {
    return 0;
  }

  double sums[LANES] = {0.0};
  double means[LANES];
  double squared_sums[LANES] = {0.0};
  double stddevs[LANES];
  double upper_thresholds[LANES];
  double lower_thresholds[LANES];
  int valid[LANES];
  for (int lane = 0; lane < LANES; lane++)
  {
    valid[lane] = 1;
  }

  npy_intp yhalf = ysize / 2;
  npy_intp xhalf = xsize / 2;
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
      for (int lane = 0; lane < LANES; lane++)
      {
        double value = row[lane];
        if (!isfinite(value))
        {
          valid[lane] = 0;
        }
        else if (valid[lane])
        {
          sums[lane] += value;
        }
      }
    }
  }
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
        if (valid[lane])
        {
          double delta = row[lane] - means[lane];
          squared_sums[lane] += delta * delta;
        }
      }
    }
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

  npy_intp upper_counts[LANES] = {0};
  npy_intp lower_counts[LANES] = {0};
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
      for (int lane = 0; lane < LANES; lane++)
      {
        if (valid[lane])
        {
          double center = image[y * width + x + lane];
          double difference = center - row[lane];
          upper_counts[lane] += difference > upper_thresholds[lane];
          lower_counts[lane] += difference < lower_thresholds[lane];
        }
      }
    }
  }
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

#if FCLIP_SIGMA_TIMING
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
  Py_RETURN_NONE;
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
#if FCLIP_SIGMA_TIMING
    {"reset_timings", reset_timings, METH_NOARGS, NULL},
    {"get_timings", get_timings, METH_NOARGS, NULL},
#endif
    {NULL, NULL, 0, NULL}};

static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT,
    "fclip_sigma_ext",
    NULL,
    -1,
    methods};

PyMODINIT_FUNC PyInit_fclip_sigma_ext(void)
{
  import_array();
  return PyModule_Create(&module);
}