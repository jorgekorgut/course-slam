# Histogram implementation of a bayes filter - combines
# convolution and multiplication of distributions, for the
# movement and measurement steps.
# 06_d_histogram_filter
# Claus Brenner, 28 NOV 2012
from pylab import plot, show, ylim
from distribution import *

def move(distribution, delta):
    """Returns a Distribution that has been moved (x-axis) by the amount of
       delta."""
    return Distribution(distribution.offset + delta, distribution.values)


def multiply(a, b):
     """Multiply two distributions and return the resulting distribution."""
     start = min(a.start(), b.start())
     end = max(a.stop(), b.stop())
     offset = 0
     first_case_detected = False
     values = []
     for i in range(start, end):
          value = a.value(i) * b.value(i)
          if value != 0:
               if not first_case_detected:
                    offset = i
                    first_case_detected = True
               values.append(value)

     multiplied_distribution = Distribution(offset, values)

     multiplied_distribution.normalize()
    
     return multiplied_distribution

def convolve(a, b):
    """Convolve distribution a and b and return the resulting new distribution."""

    distributions = []
    for i in range(a.start(),a.stop()):
        values = []
        for j in range(b.start(), b.stop()) :
            values.append(a.value(i) * b.value(j))

        distributions.append(Distribution(i + b.start(),values))

    a = Distribution.sum(distributions)

    return a  

if __name__ == '__main__':
    arena = (0,220)

    # Start position. Exactly known - a unit pulse.
    start_position = 10
    position = Distribution.unit_pulse(start_position)
    plot(position.plotlists(*arena)[0], position.plotlists(*arena)[1],
         drawstyle='steps')

    # Movement data.
    controls  =    [ 20 ] * 10

    # Measurement data. Assume (for now) that the measurement data
    # is correct. - This code just builds a cumulative list of the controls,
    # plus the start position.
    p = start_position
    measurements = []
    for c in controls:
        p += c
        measurements.append(p)

    # This is the filter loop.
    for i in range(len(controls)):
        # Move, by convolution. Also termed "prediction".
        control = Distribution.triangle(controls[i], 10)
        position = convolve(position, control)
        plot(position.plotlists(*arena)[0], position.plotlists(*arena)[1],
             color='b', drawstyle='steps')

        # Measure, by multiplication. Also termed "correction".
        measurement = Distribution.triangle(measurements[i], 10)
        position = multiply(position, measurement)
        plot(position.plotlists(*arena)[0], position.plotlists(*arena)[1],
             color='r', drawstyle='steps')

    show()
