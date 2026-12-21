# Where the results fail or say little

1. **Near the Moon, best direction.** The floor of 0.117 m/s per year is correct and useless: rules
   that approach it change the energy, and the ship drifts by thousands of kilometres. In the full
   equations 13 of 40 ships were lost even with errors reduced to 3 %. Use energy-neutral
   corrections or a regulator there.
2. **Few chances to correct.** With four to eight chances per revolution a quadratic regulator beats
   the band rules by 7 to 16 %.
3. **Accuracy below about 1 km** with this sensor. The regulator needs less fuel, and the floor does
   not know about the requirement.
4. **Large impulses.** Above two units `u`, 1 cm/s for the Earth-Moon halo orbits with this sensor,
   the continuous floor is too low by 30 % and more.
5. **Constraints on the deviation.** Deferral is not allowed then. Ceilings and the equality of the
   two problems fail; floors hold.
6. **Several growing modes, complex or defective multipliers.** Outside the domain of the programs.
7. **Coloured noise and biases.** The theory needs white innovations, so the filter must model the
   real errors. A constant unknown acceleration is not noise and is not covered.
8. **Coefficients of the orbit.** The certificate holds for the coefficients given to it. Errors of
   the integration are not enclosed.
9. **Real missions.** No ephemeris, no solar radiation pressure, no thruster schedule. The numbers
   do not predict the fuel of a mission.
