# Troubleshooting Guide: Temperature Problems (sample document)

Note: synthetic sample document for the RAG prototype.

## 1. Outlet gas temperature far below inlet gas temperature

Normally the outlet is 5 to 20 degC below the inlet. If the difference is more than 100 degC there are two possibilities.

- False air: cold air leaking in through a door, a poke hole or a damaged expansion joint. In this case the outlet temperature still moves up and down with the inlet temperature, only lower.
- Faulty outlet thermocouple: the tip is coated with material or has slipped back into the thermowell. In this case the outlet reading is smooth and does not follow the inlet at all.

Action: compare the trends. If the outlet does not follow the inlet, replace or clean the thermocouple at the next opportunity.

## 2. Material temperature very low while gas temperature is normal

If the material temperature reads below 500 degC while the inlet gas is above 800 degC, either there is no material passing the probe (feed interruption or cone blockage) or the probe is coated. Check the feed rate and the cone draft.

## 3. High inlet gas temperature

An inlet gas temperature above 1000 degC means too much fuel for the amount of feed and gas flow. Reduce fuel first. Check that the feed has not dropped and that the draft is normal. Sustained operation above 1000 degC causes coating build-up and shortens refractory life.

## 4. Temperature reading stuck or showing a round number

A value such as 99.99, 800.00 or 1375 that does not change is a substituted or saturated signal from the control system. 1375 degC is the upper range limit of a type K thermocouple and means an open circuit. Do not use these values for control or analysis.

## 5. Fast temperature swings

Swings of more than 50 degC within an hour at steady fan speed usually come from unstable feed or unstable fuel. Check the feeder and the fuel dosing before adjusting anything else.
