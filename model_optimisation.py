import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize

# Building Parameters 
C = 17440000        # Effective heat capacity (J/K)
U = 118             # Effective heat-loss coefficient (W/K)

# Heat Pump Parameters
eta = 0.4609        # Degradation factor
T_flow = 318.15     # Flow temperature (45°C)
P_max_hp = 1500     # Max heating output power in Watts


# Gas Boiler Parameters
P_max_gas = 3000     # Max heating output power in Watts
eta_boiler = 0.90     # Efficiency
gas_price = 0.06935      # £/kWh

# Comfort constrait bounds
T_min = 288.15      # Min temp (15°C)
T_max = 298.15      # Max temp (25°C)
T_initial = 293.15  # Starting at 20°C

# Needed to reduce the time step to hours to make it more practical to optimise
hours = 168
dt = 3600           # 1 hour in seconds
N = int(hours * 3600 / dt)
time_hours = np.linspace(0, hours, N, endpoint=False)

def get_outdoor_temp_array(time):
    day_length = 24 * 3600
    avg_temp = 278.15  
    amplitude = 5      
    return avg_temp + amplitude * np.sin((2 * np.pi * time * 3600 / day_length) - np.pi/2)

T_out = get_outdoor_temp_array(time_hours)

# Calculate COP for every hour
COP = np.zeros(N)
for i in range(N):
    if T_flow <= T_out[i]:
        COP[i] = 1.0
    else:
        COP[i] = eta * (T_flow / (T_flow - T_out[i]))

# Dynamic Tariff Setup (like Economy 7) (from Dev's model)
# Cheap rate: Midnight to 7 AM every day
electricity_price = np.zeros(N)
for i, t in enumerate(time_hours):
    hour_of_day = t % 24
    if 0 <= hour_of_day < 7:
        electricity_price[i] = 0.15  # 15p/kWh Off-peak # Based on Gocompare
    else:
        electricity_price[i] = 0.31  # 31p/kWh Peak


def cost_hp(P_array):
    """ Calculate total cost of the heating schedule """
    # Energy in kWh = (Power in W * dt in seconds) / 3,600,000
    energy_kwh = (P_array * dt) / (3.6e6 * COP)
    total_cost = np.sum(energy_kwh * electricity_price)
    return total_cost

def cost_gas(P_array):
    energy_kwh = (P_array / eta_boiler) * dt / 3.6e6
    total_cost = np.sum(energy_kwh * gas_price)
    return total_cost

def simulate_temperatures(P_array):
    """ Forward Euler calculation of building temperature (Much faster than solve_ivp for optimization) """
    T_sim = np.zeros(N)
    T_sim[0] = T_initial
    
    for k in range(N - 1):
        # ODE: dT/dt = (1/C) * (P_in - U*(T_in - T_out))
        dT = (P_array[k] - U * (T_sim[k] - T_out[k])) * (dt / C)
        T_sim[k+1] = T_sim[k] + dT
    return T_sim

def constraint_min_temp(P_array):
    """ Ensures T_sim >= T_min at all times """
    T_sim = simulate_temperatures(P_array)
    return T_sim - T_min

def constraint_max_temp(P_array):
    """ Ensures T_sim <= T_max at all times """
    T_sim = simulate_temperatures(P_array)
    return T_max - T_sim


# Initial guess
P_guess = np.full(N, P_max_hp * 0.5)

# Bounds: Power must be between 0 and P_max_hp
bounds = [(0, P_max_hp) for _ in range(N)]

# Temp constraints
cons = [
    {'type': 'ineq', 'fun': constraint_min_temp},
    {'type': 'ineq', 'fun': constraint_max_temp}
]

# Optimisation of HP
res_hp = minimize(cost_hp, P_guess, method='SLSQP', bounds=bounds, constraints=cons, options={'maxiter': 500})
P_opt_hp = res_hp.x
T_opt_hp = simulate_temperatures(P_opt_hp)
cost_hp = res_hp.fun

# Calculate Energy Consumption for HP
hp_energy_joules_per_step = (P_opt_hp * dt) / COP
total_hp_kwh = np.sum(hp_energy_joules_per_step) / 3600000

# Optimisation of Gas boilers
res_gas = minimize(cost_gas, P_guess, method='SLSQP', bounds=bounds, constraints=cons, options={'maxiter': 500})
P_opt_gas = res_gas.x
T_opt_gas = simulate_temperatures(P_opt_gas)
cost_gas = res_gas.fun

# Calculate Energy Consumption for Gas
gas_energy_joules_per_step = (P_opt_gas * dt) / eta_boiler
gas_input_power = P_opt_gas / eta_boiler
total_gas_kwh = np.sum(gas_energy_joules_per_step) / 3600000

# ----Heat Pump ---
fig1, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 10), sharex=True)

# Plot Temperatures
ax1.plot(time_hours, T_opt_hp - 273.15, label="Optimal Indoor Temp (°C)", color='red')
ax1.plot(time_hours, T_out - 273.15, label="Outdoor Temp (°C)", color='blue', linestyle='--')
ax1.axhline(T_min - 273.15, color='black', linestyle=':', label="Min Comfort (15°C)")
ax1.axhline(T_max - 273.15, color='gray', linestyle=':', label="Max Comfort (25°C)")
ax1.set_ylabel("Temperature (°C)")
ax1.set_title(f"Optimized Heat Pump Strategy (Total Cost: £{res_hp.fun:.2f}, Total Energy: {total_hp_kwh:.2f} kWh)")
ax1.legend(loc='upper right')
ax1.grid(True, alpha=0.3)

# Plot Power
ax2.plot(time_hours, P_opt_hp / 1000, label="Optimal Heating Power (kW)", color='orange', drawstyle='steps-post')
ax2.axhline(P_max_hp / 1000, color='red', linestyle=':', label=f"Max Power ({P_max_hp/1000} kW)")
ax2.set_ylabel("Power (kW)")
ax2.legend(loc='upper right')
ax2.grid(True, alpha=0.3)

# Plot Tariff & COP
ax3.plot(time_hours, electricity_price, label="Tariff (£/kWh)", color='green', drawstyle='steps-post')
ax3b = ax3.twinx()
ax3b.plot(time_hours, COP, label="COP", color='purple', linestyle=':')
ax3.set_xlabel("Time (Hours)")
ax3.set_ylabel("Tariff (£/kWh)")
ax3b.set_ylabel("COP")
ax3.legend(loc='upper left')
ax3b.legend(loc='upper right')
ax3.grid(True, alpha=0.3)


# ---- Combi Boiler ---
fig2, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)

# Plot Temperatures
ax1.plot(time_hours, T_opt_gas - 273.15, label="Optimal Indoor Temp (°C)", color='red')
ax1.plot(time_hours, T_out - 273.15, label="Outdoor Temp (°C)", color='blue', linestyle='--')
ax1.axhline(T_min - 273.15, color='b', linestyle=':', label="Min Comfort (15°C)")
ax1.axhline(T_max - 273.15, color='r', linestyle=':', label="Max Comfort (25°C)")
ax1.set_ylabel("Temperature (°C)")
ax1.set_title(f"Optimized Combi Boiler Strategy (Total Cost: £{res_gas.fun:.2f}, Total Energy: {total_gas_kwh:.2f} kWh)")
ax1.legend(loc='upper right')
ax1.grid(True, alpha=0.3)

# Plot Power
ax2.plot(time_hours, P_opt_gas / 1000, label="Optimal Heating Power (kW)", color='orange', drawstyle='steps-post')
ax2.axhline(P_max_gas / 1000, color='red', linestyle=':', label=f"Max Power ({P_max_gas/1000} kW)")
ax2.plot(time_hours, np.array(gas_input_power)/1000, label="Gas Input (kW)", color='black', linestyle='--', alpha=0.5)
ax2.set_ylabel("Power (kW)")
ax2.legend(loc='upper right')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()