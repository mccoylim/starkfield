# continues fit_nd.py
from starkfield.fit.uncertainty import bootstrap, leave_one_out, profile

resampled = bootstrap(result, n=30, kind="residual")
print("        value  linear  scaled  bootstrap     profile, 68 %")
for name in result.free:
    interval = profile(result, name)
    print(f"{name} {result.values[name]:8.0f} {result.errors[name]:7.0f} "
          f"{result.scaled_errors[name]:7.0f} {resampled.errors[name]:10.0f} "
          f"{interval.lower:9.0f} to {interval.upper:.0f}")

left_out = leave_one_out(result)
print(f"rms in the fit {result.rms:.1f}, of levels left out {left_out.rms:.1f} cm^-1")
g = result.scheme().g_tensor(0)
print("g along c and across it:", round(g.along([0, 0, 1]), 2), round(g.along([1, 0, 0]), 2),
      "(measured 2.034, 2.535)")
