#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <numpy/arrayobject.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

#include "../sorting/sorting.c"

#define LANES 8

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
  return count;
}

static double compute_sigma(const double *samples, npy_intp count)
{
  if (count == 0)
  {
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
  return sqrt(squared_sum / (double)count);
}

static double compute_median(double *samples, npy_intp count, double center)
{
  if (count == 0)
  {
    return isnan(center) ? NAN : center;
  }

  sort_doubles(samples, (int)count);
  if (count % 2 == 0)
  {
    return (samples[count / 2 - 1] + samples[count / 2]) / 2.0;
  }
  return samples[count / 2];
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

  for (npy_intp i = 0; i < count; i++)
  {
    double difference = center - samples[i];
    upper_count += difference > upper_threshold;
    lower_count += difference < lower_threshold;
  }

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
  return (PyArrayObject *)PyArray_FROM_OTF((PyObject *)input, NPY_DOUBLE,
                                           NPY_ARRAY_IN_ARRAY);
}

static PyObject *clip_pass(PyObject *self, PyObject *args)
{
  PyArrayObject *input_arg;
  Py_ssize_t xsize, ysize;
  double sigma_lower, sigma_upper;
  int exclude_center, need_medians;
  if (!PyArg_ParseTuple(args, "O!nnddip", &PyArray_Type, &input_arg, &xsize,
                        &ysize, &sigma_lower, &sigma_upper, &exclude_center,
                        &need_medians))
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
  PyArrayObject *mask = (PyArrayObject *)PyArray_SimpleNew(2, dimensions, NPY_BOOL);
  PyArrayObject *medians = need_medians
                               ? (PyArrayObject *)PyArray_SimpleNew(2, dimensions, NPY_DOUBLE)
                               : NULL;
  if (mask == NULL || (need_medians && medians == NULL))
  {
    Py_XDECREF(mask);
    Py_XDECREF(medians);
    Py_DECREF(input);
    return NULL;
  }

  size_t allocation_count = max_neighbors > 0 ? (size_t)max_neighbors : 1;
  double *samples = (double *)malloc(allocation_count * sizeof(double));
  if (samples == NULL)
  {
    Py_DECREF(mask);
    Py_XDECREF(medians);
    Py_DECREF(input);
    PyErr_NoMemory();
    return NULL;
  }

  const double *image = (const double *)PyArray_DATA(input);
  npy_bool *mask_data = (npy_bool *)PyArray_DATA(mask);
  double *median_data = need_medians ? (double *)PyArray_DATA(medians) : NULL;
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

  free(samples);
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

static PyMethodDef methods[] = {
    {"clip_pass", clip_pass, METH_VARARGS, NULL},
    {"median_map", median_map, METH_VARARGS, NULL},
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