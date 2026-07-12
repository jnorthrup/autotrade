'use strict';

const {
  asPositiveInteger,
  asNonNegativeInteger,
  asSeriesId,
  asFiniteNumber,
  asFloat64Array
} = require('./double_vector_boundary');

const assert = require('assert');

function testAsPositiveInteger() {
  console.log('Testing asPositiveInteger...');

  // Happy paths
  assert.strictEqual(asPositiveInteger(1, 'test'), 1);
  assert.strictEqual(asPositiveInteger(100, 'test'), 100);

  // Edge cases - RangeError
  assert.throws(() => asPositiveInteger(0, 'test'), RangeError);
  assert.throws(() => asPositiveInteger(-1, 'test'), RangeError);

  // Edge cases - TypeError
  assert.throws(() => asPositiveInteger(0.5, 'test'), TypeError);
  assert.throws(() => asPositiveInteger(Infinity, 'test'), TypeError);
  assert.throws(() => asPositiveInteger(-Infinity, 'test'), TypeError);
  assert.throws(() => asPositiveInteger(NaN, 'test'), TypeError);
  assert.throws(() => asPositiveInteger("1", 'test'), TypeError);
}

function testAsNonNegativeInteger() {
  console.log('Testing asNonNegativeInteger...');

  // Happy paths
  assert.strictEqual(asNonNegativeInteger(0, 'test'), 0);
  assert.strictEqual(asNonNegativeInteger(100, 'test'), 100);

  // Edge cases - RangeError
  assert.throws(() => asNonNegativeInteger(-1, 'test'), RangeError);

  // Edge cases - TypeError
  assert.throws(() => asNonNegativeInteger(0.5, 'test'), TypeError);
  assert.throws(() => asNonNegativeInteger(Infinity, 'test'), TypeError);
  assert.throws(() => asNonNegativeInteger(-Infinity, 'test'), TypeError);
  assert.throws(() => asNonNegativeInteger(NaN, 'test'), TypeError);
  assert.throws(() => asNonNegativeInteger("1", 'test'), TypeError);
}

function testAsSeriesId() {
  console.log('Testing asSeriesId...');

  // Happy paths
  assert.strictEqual(asSeriesId(0, 10), 0);
  assert.strictEqual(asSeriesId(9, 10), 9);

  // Edge cases - RangeError
  assert.throws(() => asSeriesId(-1, 10), RangeError);
  assert.throws(() => asSeriesId(10, 10), RangeError);
  assert.throws(() => asSeriesId(11, 10), RangeError);

  // Edge cases - TypeError
  assert.throws(() => asSeriesId(0.5, 10), TypeError);
  assert.throws(() => asSeriesId(NaN, 10), TypeError);
  assert.throws(() => asSeriesId(Infinity, 10), TypeError);
}

function testAsFiniteNumber() {
  console.log('Testing asFiniteNumber...');

  // Happy paths
  assert.strictEqual(asFiniteNumber(0, 'test'), 0);
  assert.strictEqual(asFiniteNumber(1.5, 'test'), 1.5);
  assert.strictEqual(asFiniteNumber(-10.2, 'test'), -10.2);

  // Edge cases - TypeError
  assert.throws(() => asFiniteNumber(Infinity, 'test'), TypeError);
  assert.throws(() => asFiniteNumber(-Infinity, 'test'), TypeError);
  assert.throws(() => asFiniteNumber(NaN, 'test'), TypeError);
  assert.throws(() => asFiniteNumber("1.5", 'test'), TypeError);
}

function testAsFloat64Array() {
  console.log('Testing asFloat64Array...');

  // Happy paths
  const f64 = new Float64Array(10);
  assert.strictEqual(asFloat64Array(f64, 'test'), f64);

  // Edge cases - TypeError
  assert.throws(() => asFloat64Array([], 'test'), TypeError);
  assert.throws(() => asFloat64Array(new Int32Array(10), 'test'), TypeError);
  assert.throws(() => asFloat64Array(null, 'test'), TypeError);
  assert.throws(() => asFloat64Array(undefined, 'test'), TypeError);
  assert.throws(() => asFloat64Array({}, 'test'), TypeError);
}

try {
  testAsPositiveInteger();
  testAsNonNegativeInteger();
  testAsSeriesId();
  testAsFiniteNumber();
  testAsFloat64Array();
  console.log('\nAll boundary validation tests PASSED!');
} catch (error) {
  console.error('\nTest failed:');
  console.error(error);
  process.exit(1);
}
