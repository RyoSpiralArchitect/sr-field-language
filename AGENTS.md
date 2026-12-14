# Experiment workflow

- Use SpiralReality-furnace for experiments. When the `spiralreality-furnace` skill is available, follow it. Check load and GPU availability before dispatching. Keep runs separate from other jobs.
- The launcher sends a committed snapshot. A test or offline wiring check can use tiny random weights. Report those separately from pretrained runs.
- Keep the declared F0 readout, calibration, tokenizer, sample counts and evaluation keys fixed within a run. Record deviations and failed attempts. Never expose private labels, predictions or hidden frame metadata to the observation path.
- Treat any evaluation used to select a change as development data. Report both damage and repair when adding interventions.
