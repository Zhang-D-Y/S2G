"""Golden-only virtual-clock selection, independent of candidate observations."""
from decimal import Decimal,ROUND_CEILING
from .common import require

RULE={'schema':'s2g.threshold-clock-rule.v1','calibration_period_ns':50.0,
      'input_max_ns':2.0,'input_min_ns':0.2,'output_max_ns':2.0,'output_min_ns':0.2,
      'driving_cell':'BUF_X1','driving_pin':'Z','output_load_pf':0.005,
      'minimum_fractional_margin':0.20,'minimum_absolute_margin_ns':0.5,
      'period_quantum_ns':0.1,'golden_repeats_per_profile':2,
      'formula':'ceil_0.1ns(max(max(T0-slack)/0.8, max(T0-slack)+0.5ns))',
      'scope':'one common period for 12/4 and 16/4; unchanged synthesis recipe and IO model; no candidate-based retuning'}


def select(slacks):
    require(slacks,'golden measurements required')
    t0=Decimal(str(RULE['calibration_period_ns']))
    require(all(x is not None and Decimal(str(x)).is_finite() for x in slacks),'finite constrained slacks required')
    effective=max(t0-Decimal(str(s)) for s in slacks)
    require(effective>0,'invalid effective golden delay')
    target=max(effective/Decimal('0.8'),effective+Decimal('0.5'))
    quantum=Decimal('0.1');period=(target/quantum).to_integral_value(rounding=ROUND_CEILING)*quantum
    return {'effective_required_period_ns':float(effective),'selected_period_ns':float(period)}


def sdc(period):
    require(period>0,'positive clock period required')
    return ('# Golden-calibrated development virtual IO clock; not a production requirement.\n'
        f'create_clock -name virtual_io -period {period:.1f}\n'
        'set_input_delay -clock virtual_io -max 2.0 [all_inputs]\n'
        'set_input_delay -clock virtual_io -min 0.2 [all_inputs]\n'
        'set_output_delay -clock virtual_io -max 2.0 [all_outputs]\n'
        'set_output_delay -clock virtual_io -min 0.2 [all_outputs]\n'
        'set_driving_cell -lib_cell BUF_X1 -pin Z [all_inputs]\n'
        'set_load 0.005 [all_outputs]\n')


def confirm(period,slacks):
    require(slacks and all(x is not None for x in slacks),'all confirmation slacks required')
    return min(slacks)>=max(RULE['minimum_absolute_margin_ns'],RULE['minimum_fractional_margin']*period)-1e-6
