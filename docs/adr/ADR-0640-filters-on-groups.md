# ADR-0640: Filters whose state is a rotation, a pose or a product of them

- Status: Accepted
- Date: 2026-12-24
- Builds on: ADR-0637, ADR-0638, ADR-0639

## Context

`inverse.filtering` had filters for vectors. An attitude had to be squeezed into three angles or into
a quaternion with four numbers and one condition. `engineering.aerospace.attitude_estimation` has a
filter for one satellite, `measurement.frames` has rotation errors, but nothing worked for a pose, for
inertial navigation or for a map with landmarks.

The literature offers filters that work with an error in the body frame and filters with an error in
the base frame, and reports large differences between them. A decision needed to know where the
difference comes from.

## Decision

1. `GroupModel` holds the law of the first state, a transition written with the operations of the
   group, the noise of the transition in the body frame, and named sensors. In each step any subset of
   the sensors can have a reading. All derivatives come from dual numbers.
2. The two errors differ by a known matrix. The prediction and the gain are therefore the same for both,
   and there is no choice of a frame for the prediction.
3. The choice appears when the covariance is carried to the new mean. The usual rule of differentials
   makes both frames equal, and it is **not** used. The covariance is kept constant in the frame of the
   sensor instead. If the reading does not change under some motions of this frame, the information
   about these motions stays exactly the same. Section 8 of the
   [derivations](../research/groups-and-operators/derivations.md) has the proof.
4. Every sensor names its frame. The documentation gives one question that decides: which motions
   does the sensor not see?
5. Up to five linearizations of a reading are the default. A step that makes the sum of squares larger
   is halved. Without an inverse of the covariance of the state, singular covariances are allowed.
6. The unscented filter, the smoother and the particle filter use the same model.
7. `inertial_step` is the closed form for attitude, velocity and position.
   `InertialIncrement` combines readings with covariance and with the derivative for the biases.
   `inertial_model` turns increments into a model, with or without biases.

Not done: filters that change their frame during the run, correlated noise of transition and sensors,
and a filter for a rotating base frame. The rotation of the Earth must be part of the transition of
the user.

## Measurements

**Distance from the exact law** after three readings of directions, without motion in between.
Divergence of Kullback and Leibler, mean of 40 problems, exact moments by integration. "Inside" means
that known directions are seen from the body, "outside" that directions of the body are seen from the
base frame.

| Problem (deviations of the start and of a reading, radian) | right frame, 5 linearizations | wrong frame, 5 | right frame, 1 | wrong frame, 1 | sigma points, right frame |
|---|---|---|---|---|---|
| one direction inside, 0.3 / 0.1 | 0.006 | 0.057 | 0.058 | 0.975 | 0.035 |
| two directions inside, 0.3 / 0.1 | 0.007 | 0.008 | 0.173 | 0.211 | 0.154 |
| two directions inside, 0.6 / 0.2 | 0.034 | 0.037 | 1.180 | 1.639 | 0.647 |
| one direction outside, 0.3 / 0.1 | 0.005 | 0.044 | 0.033 | 0.852 | 0.034 |
| two directions outside, 0.6 / 0.2 | 0.023 | 0.027 | 1.041 | 1.696 | 0.456 |

The frame matters when a direction is unknown. When everything is seen, the repeated linearization
matters more.

**A vehicle among four unknown landmarks**, 60 steps, 60 runs, start error 5 degrees:

| Filter | claimed deviation of the heading | mean normalized error at the end (1 is right) |
|---|---|---|
| on the group, base frame | 5.06 degrees | 1.07 |
| usual coordinates | 2.4 degrees | 6.2 |
| usual coordinates, sigma points | 3.1 degrees | 2.1 |

Without the decision of item 3, so with the rule of differentials, the filter on the group claims 2.8
degrees as well. More linearizations do not help the usual filter; they make its claim smaller.

**Group-affine systems.** For 200 random states, readings and errors of up to 3 radian, one step of
inertial navigation moves the error with the same matrix within `1e-12`.

**Inertial navigation with positions** (biases, 20 seconds): with initial errors of 3 degrees the mean
normalized error is between 0.92 and 1.05. With 20 degrees it grows to 2.1: the law is then not
described by a mean and a covariance.

## Consequences

- A wrong frame gives no error message, only covariances that are too small. Simulated runs with
  `normalized_errors` and `nees_test` show it.
- The cost is that of dual numbers with as many tangents as the group has dimensions: about one
  millisecond for a step of an attitude, ten for inertial navigation with biases.
