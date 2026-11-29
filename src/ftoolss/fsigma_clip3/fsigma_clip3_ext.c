#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <numpy/arrayobject.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "../sorting/sorting.c"

static int validate_window(Py_ssize_t xsize, Py_ssize_t ysize, Py_ssize_t zsize)
{
  if (xsize <= 0 || xsize % 2 == 0 || ysize <= 0 || ysize % 2 == 0 ||
      zsize <= 0 || zsize % 2 == 0)
  {
    PyErr_SetString(PyExc_ValueError, "window sizes must be positive odd integers");
    return -1;
  }
  return 0;
}

static int get_array_size(PyArrayObject *input, Py_ssize_t xsize,
                          Py_ssize_t ysize, Py_ssize_t zsize,
                          npy_intp *depth, npy_intp *height, npy_intp *width,
                          npy_intp *max_neighbors)
{
  if (PyArray_NDIM(input) != 3)
  {
    PyErr_SetString(PyExc_ValueError, "input_array must be 3-dimensional");
    return -1;
  }
  if (validate_window(xsize, ysize, zsize) != 0)
  {
    return -1;
  }

  *depth = PyArray_DIM(input, 0);
  *height = PyArray_DIM(input, 1);
  *width = PyArray_DIM(input, 2);
  npy_intp zcount = *depth < zsize ? *depth : zsize;
  npy_intp ycount = *height < ysize ? *height : ysize;
  npy_intp xcount = *width < xsize ? *width : xsize;
  *max_neighbors = zcount * ycount * xcount;
  if (*max_neighbors > INT_MAX)
  {
    PyErr_SetString(PyExc_OverflowError, "neighborhood is too large to sort");
    return -1;
  }
  return 0;
}

static npy_intp collect_samples(const double *image, npy_intp depth,
                                npy_intp height, npy_intp width,
                                npy_intp z, npy_intp y, npy_intp x,
                                Py_ssize_t xsize, Py_ssize_t ysize,
                                Py_ssize_t zsize, int exclude_center,
                                double *samples)
{
  npy_intp zhalf = zsize / 2;
  npy_intp yhalf = ysize / 2;
  npy_intp xhalf = xsize / 2;
  npy_intp zstart = z > zhalf ? z - zhalf : 0;
  npy_intp ystart = y > yhalf ? y - yhalf : 0;
  npy_intp xstart = x > xhalf ? x - xhalf : 0;
  npy_intp zend = zhalf > depth - 1 - z ? depth - 1 : z + zhalf;
  npy_intp yend = yhalf > height - 1 - y ? height - 1 : y + yhalf;
  npy_intp xend = xhalf > width - 1 - x ? width - 1 : x + xhalf;
  npy_intp count = 0;

  for (npy_intp nz = zstart; nz <= zend; nz++)
  {
    for (npy_intp ny = ystart; ny <= yend; ny++)
    {
      for (npy_intp nx = xstart; nx <= xend; nx++)
      {
        if (exclude_center && nz == z && ny == y && nx == x)
        {
          continue;
        }
        double value = image[(nz * height + ny) * width + nx];
        if (!isnan(value))
        {
          samples[count++] = value;
        }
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

static void process_voxel(const double *image, npy_intp depth,
                          npy_intp height, npy_intp width,
                          npy_intp z, npy_intp y, npy_intp x,
                          Py_ssize_t xsize, Py_ssize_t ysize,
                          Py_ssize_t zsize, double sigma_lower,
                          double sigma_upper, int exclude_center,
                          int need_medians, npy_bool *mask,
                          double *median_cache, double *samples)
{
  npy_intp index = (z * height + y) * width + x;
  double center = image[index];
  npy_intp count = collect_samples(image, depth, height, width, z, y, x,
                                   xsize, ysize, zsize, exclude_center, samples);
  double stddev = compute_sigma(samples, count);
  double upper_threshold = sigma_upper * stddev;
  double lower_threshold = -sigma_lower * stddev;
  npy_intp upper_count = 0;
  npy_intp lower_count = 0;
  for (npy_intp i = 0; i < count; i++)
  {
    double difference = center - samples[i];
    upper_count += difference > upper_threshold;
    lower_count += difference < lower_threshold;
  }

  int upper_tie = count > 0 && count % 2 == 0 && upper_count == count / 2;
  int lower_tie = count > 0 && count % 2 == 0 && lower_count == count / 2;
  int hit = (!upper_tie && upper_count > count / 2) ||
            (!lower_tie && lower_count > count / 2);
  int median_ready = 0;
  double median = NAN;
  if (upper_tie || lower_tie)
  {
    median = compute_median(samples, count, center);
    median_ready = 1;
    double difference = center - median;
    if ((upper_tie && difference > upper_threshold) ||
        (lower_tie && difference < lower_threshold))
    {
      hit = 1;
    }
  }

  mask[index] = hit;
  if (need_medians && (isnan(center) || hit))
  {
    if (!median_ready)
    {
      median = compute_median(samples, count, center);
    }
    median_cache[index] = median;
  }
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

static PyObject *clip_image3(PyObject *self, PyObject *args)
{
  PyArrayObject *input_arg;
  Py_ssize_t xsize, ysize, zsize;
  double sigma_lower, sigma_upper, maxiters;
  int exclude_center, fill;
  if (!PyArg_ParseTuple(args, "O!nnndddip", &PyArray_Type, &input_arg,
                        &xsize, &ysize, &zsize, &sigma_lower, &sigma_upper,
                        &maxiters, &exclude_center, &fill))
  {
    return NULL;
  }

  PyArrayObject *input = (PyArrayObject *)PyArray_FROM_OTF(
      (PyObject *)input_arg, NPY_DOUBLE, NPY_ARRAY_IN_ARRAY);
  if (input == NULL)
  {
    return NULL;
  }

  npy_intp depth, height, width, max_neighbors;
  if (get_array_size(input, xsize, ysize, zsize, &depth, &height, &width,
                     &max_neighbors) != 0)
  {
    Py_DECREF(input);
    return NULL;
  }

  PyArrayObject *output = (PyArrayObject *)PyArray_NewCopy(input_arg, NPY_CORDER);
  if (output == NULL)
  {
    Py_DECREF(input);
    return NULL;
  }

  npy_intp voxel_count = depth * height * width;
  size_t voxel_slots = voxel_count > 0 ? (size_t)voxel_count : 1;
  size_t sample_slots = max_neighbors > 0 ? (size_t)max_neighbors : 1;
  npy_intp candidate_count = -1;
  int completed_pass = 0;
  double *image = (double *)malloc(voxel_slots * sizeof(double));
  double *samples = (double *)malloc(sample_slots * sizeof(double));
  double *median_cache = fill ? (double *)malloc(voxel_slots * sizeof(double)) : NULL;
  double *fill_medians = fill ? (double *)malloc(voxel_slots * sizeof(double)) : NULL;
  npy_bool *mask = (npy_bool *)calloc(voxel_slots, sizeof(npy_bool));
  npy_bool *candidate_flags = (npy_bool *)calloc(voxel_slots, sizeof(npy_bool));
  npy_intp *candidates = (npy_intp *)malloc(voxel_slots * sizeof(npy_intp));
  npy_intp *hits = (npy_intp *)malloc(voxel_slots * sizeof(npy_intp));
  if (image == NULL || samples == NULL ||
      (fill && (median_cache == NULL || fill_medians == NULL)) ||
      mask == NULL || candidate_flags == NULL || candidates == NULL || hits == NULL)
  {
    PyErr_NoMemory();
    goto error;
  }

  if (voxel_count > 0)
  {
    memcpy(image, PyArray_DATA(input), (size_t)voxel_count * sizeof(double));
  }
  if (PyTypeNum_ISINTEGER(PyArray_TYPE(output)) && maxiters > 0.0)
  {
    PyErr_SetString(PyExc_ValueError, "cannot convert float NaN to integer");
    goto error;
  }

  for (npy_intp iteration = 0; (double)iteration < maxiters; iteration++)
  {
    memset(mask, 0, (size_t)voxel_count * sizeof(npy_bool));
    if (candidate_count < 0)
    {
      for (npy_intp z = 0; z < depth; z++)
      {
        for (npy_intp y = 0; y < height; y++)
        {
          for (npy_intp x = 0; x < width; x++)
          {
            process_voxel(image, depth, height, width, z, y, x,
                          xsize, ysize, zsize, sigma_lower, sigma_upper,
                          exclude_center, fill, mask, median_cache, samples);
          }
        }
      }
    }
    else
    {
      for (npy_intp i = 0; i < candidate_count; i++)
      {
        npy_intp index = candidates[i];
        npy_intp x = index % width;
        npy_intp y = (index / width) % height;
        npy_intp z = index / (width * height);
        process_voxel(image, depth, height, width, z, y, x,
                      xsize, ysize, zsize, sigma_lower, sigma_upper,
                      exclude_center, fill, mask, median_cache, samples);
      }
    }
    completed_pass = 1;

    npy_intp hit_count = 0;
    for (npy_intp i = 0; i < voxel_count; i++)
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

    for (npy_intp i = 0; i < hit_count; i++)
    {
      if (set_output_value(output, hits[i], NAN, image) != 0)
      {
        goto error;
      }
    }
    if ((double)(iteration + 1) >= maxiters)
    {
      continue;
    }

    memset(candidate_flags, 0, (size_t)voxel_count * sizeof(npy_bool));
    npy_intp zhalf = zsize / 2;
    npy_intp yhalf = ysize / 2;
    npy_intp xhalf = xsize / 2;
    for (npy_intp i = 0; i < hit_count; i++)
    {
      npy_intp x = hits[i] % width;
      npy_intp y = (hits[i] / width) % height;
      npy_intp z = hits[i] / (width * height);
      npy_intp zstart = z > zhalf ? z - zhalf : 0;
      npy_intp ystart = y > yhalf ? y - yhalf : 0;
      npy_intp xstart = x > xhalf ? x - xhalf : 0;
      npy_intp zend = zhalf > depth - 1 - z ? depth - 1 : z + zhalf;
      npy_intp yend = yhalf > height - 1 - y ? height - 1 : y + yhalf;
      npy_intp xend = xhalf > width - 1 - x ? width - 1 : x + xhalf;
      for (npy_intp cz = zstart; cz <= zend; cz++)
      {
        for (npy_intp cy = ystart; cy <= yend; cy++)
        {
          for (npy_intp cx = xstart; cx <= xend; cx++)
          {
            candidate_flags[(cz * height + cy) * width + cx] = 1;
          }
        }
      }
    }

    candidate_count = 0;
    for (npy_intp i = 0; i < voxel_count; i++)
    {
      if (candidate_flags[i])
      {
        candidates[candidate_count++] = i;
      }
    }
    npy_intp footprint =
        (depth < zsize ? depth : zsize) *
        (height < ysize ? height : ysize) *
        (width < xsize ? width : xsize);
    if (footprint > 0 && candidate_count >= (voxel_count + footprint - 1) / footprint)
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
    for (npy_intp i = 0; i < voxel_count; i++)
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
    while (has_nan)
    {
      has_nan = 0;
      for (npy_intp z = 0; z < depth; z++)
      {
        for (npy_intp y = 0; y < height; y++)
        {
          for (npy_intp x = 0; x < width; x++)
          {
            npy_intp index = (z * height + y) * width + x;
            npy_intp count = collect_samples(image, depth, height, width,
                                             z, y, x, xsize, ysize, zsize,
                                             exclude_center, samples);
            fill_medians[index] = compute_median(samples, count, image[index]);
          }
        }
      }
      for (npy_intp i = 0; i < voxel_count; i++)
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
    }
  }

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

static PyMethodDef methods[] = {
    {"clip_image3", clip_image3, METH_VARARGS, NULL},
    {NULL, NULL, 0, NULL}};

static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT,
    "fsigma_clip3_ext",
    NULL,
    -1,
    methods};

PyMODINIT_FUNC PyInit_fsigma_clip3_ext(void)
{
  import_array();
  return PyModule_Create(&module);
}