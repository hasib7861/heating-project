import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# Building Parameters 
C = 17440000  #5e6       # Effective heat capacity (J/K)
U = 118      # Effective heat-loss coefficient (W/K) 

# Heat Pump Parameters
P_max_hp = 1500 #U * (T_design_indoor - T_design_outdoor) # ~29.7 kW for U=990
eta = 0.4609    # Degradation factor (0 < eta < 1) 
T_flow = 318.15  # Flow temperature (T_H) in Kelvin (45°C) (Probably won't be constant in real world)
electricity_price = 0.26311      # £/kWh
              
# Gas Boiler Parameters
P_max_gas = 3000     # Max heating output power in Watts
eta_boiler = 0.90     # Efficiency
gas_price = 0.06935      # £/kWh

# Simulation Settings
t_start = 0
t_end = 168 * 3600  # 24 hours in seconds
dt = 60            
t_eval = np.arange(t_start, t_end, dt)

# Initial Conditions
T_in_initial = 288.15 # Start at 15°C (in Kelvin)   

# COP data for Heat Pumps
measured_data = {
    35: 4.5,  # measured_cop at Flow=35°C
    45: 3.2,  # measured_cop at Flow=45°C
    55: 2.5   # measured_cop at Flow=55°C
}

def get_outdoor_temp(t):
    day_length = 24 * 3600
    avg_temp = 278.15  # 5°C
    amplitude = 5      # +/- 5 degrees
    # Shift sine wave so min is at t approx 4am
    return avg_temp + amplitude * np.sin((2 * np.pi * t / day_length) - np.pi/2)


def get_cop(T_hot, T_cold, efficiency_factor):
    # Prevent division by zero if T_H == T_C
    if T_hot <= T_cold:
        return 1.0 
    
    cop_carnot = T_hot / (T_hot - T_cold)
    return efficiency_factor * cop_carnot

def heating_strategy(t, T_current, P_limit):
    T_min = 288.15
    T_max = 298.15
    
    if T_current < T_min:
        return P_limit
    elif T_current > T_max:
        return 0
    else:
        return P_limit * 0.8 # Maintain

def heating_strategy2(t, T_current, T_outdoor, P_limit):

    T_min = 288.15 # 15°C
    T_max = 298.15 # 25°C
    T_target = 293.15 # 20°C
    
    if T_current < T_target:
        return P_limit
    elif T_current > T_max:
        return 0
    else:
        # Weather compensation: Supply exactly what is lost
        P_required = U * (T_target - T_outdoor)
        return max(0, min(P_limit, P_required))

def building_model(t, y, P_limit):
    """
    The Differential Equation: C * dT_in/dt = P_in(t) - U(T_in - T_out) 
    """
    T_in = y[0]
    T_out = get_outdoor_temp(t)
    
    # Get heating power from strategy
    # P_in = heating_strategy(t, T_in, P_limit)
    P_in = heating_strategy2(t, T_in, T_out, P_limit)
    
    # Calculate derivative dT/dt
    # dT/dt = (1/C) * (P_in - U*(T_in - T_out))
    dT_dt = (1/C) * (P_in - U * (T_in - T_out))
    
    return [dT_dt]

# Solve the ODE
# 1. Heat Pump Simulation
solution_hp = solve_ivp(building_model, [t_start, t_end], [T_in_initial], t_eval=t_eval, args=(P_max_hp,))

time = solution_hp.t
T_indoor_hp = solution_hp.y[0]
T_outdoor = [get_outdoor_temp(t) for t in time]

# Calculate Power and Energy Consumption
# heating_power_delivered_hp = [heating_strategy(t, T, P_max_hp) for t, T in zip(time, T_indoor_hp)]
heating_power_delivered_hp = [heating_strategy2(t, T_in, T_out, P_max_hp) for t, T_in, T_out in zip(time, T_indoor_hp, T_outdoor)]
electrical_power_consumed = []
instantaneous_cop = []

for i, t in enumerate(time):
    # Heat pump source temp is T_outdoor (Air Source)
    # T_H is the flow temperature of the radiator system
    current_cop = get_cop(T_flow, T_outdoor[i], eta)
    instantaneous_cop.append(current_cop)
    
    # Electrical Work W = Q_H / COP 
    w_input = heating_power_delivered_hp[i] / current_cop
    electrical_power_consumed.append(w_input)

# Total Energy (Joules -> kWh)
total_energy_kwh = np.trapezoid(electrical_power_consumed, time) / (3.6e6)
total_energy_cost = total_energy_kwh * electricity_price

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

# Plot 1: Temperatures
ax1.plot(time/3600, [t - 273.15 for t in T_indoor_hp], label="Indoor Temp (°C)")
ax1.plot(time/3600, [t - 273.15 for t in T_outdoor], label="Outdoor Temp (°C)", linestyle="--")
ax1.axhline(15, color='b', linestyle='--', alpha=0.5, label="Min (15°C)")
ax1.axhline(25, color='r', linestyle='--', alpha=0.5, label="Max (25°C)")
ax1.set_ylabel("Temperature (°C)")
ax1.set_title(f"Heat Pump Thermal Response (Total Cost: £{total_energy_cost:.2f}, Total Energy: {total_energy_kwh:.2f} kWh)")
ax1.legend()
ax1.grid(True)

# Plot 2: Power & COP
ax1b = ax2.twinx() # Secondary axis for COP
ax2.plot(time/3600, np.array(heating_power_delivered_hp)/1000, color='orange', label="Heat Delivered (kW)", alpha=0.6)
ax2.plot(time/3600, np.array(electrical_power_consumed)/1000, color='blue', label="Elec. Consumed (kW)", alpha=0.6)
ax1b.plot(time/3600, instantaneous_cop, color='green', linestyle=':', label="COP")

ax2.set_xlabel("Time (Hours)")
ax2.set_ylabel("Power (kW)")
ax1b.set_ylabel("Coefficient of Performance (COP)")
ax2.legend(loc='upper left')
ax1b.legend(loc='upper right')
ax2.grid(True)

fig.tight_layout()

# Gas Boiler Simulation
solution_gas = solve_ivp(building_model, [t_start, t_end], [T_in_initial], t_eval=t_eval, args=(P_max_gas,))
T_indoor_gas = solution_gas.y[0]

# Calculate Gas Consumption
# heating_power_delivered_gas = [heating_strategy(t, T, P_max_gas) for t, T in zip(time, T_indoor_gas)]
heating_power_delivered_gas = [heating_strategy2(t, T_in, T_out, P_max_gas) for t, T_in, T_out in zip(time, T_indoor_gas, T_outdoor)]
gas_input_power = [p / eta_boiler for p in heating_power_delivered_gas]

total_gas_kwh = np.trapezoid(gas_input_power, time) / 3.6e6
total_gas_cost = total_gas_kwh * gas_price

# Gas Boiler
fig2, (ax3, ax4) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

# Plot Temperatures
ax3.set_title(f"Gas Boiler Response (Total Cost: £{total_gas_cost:.2f}), Total Energy: {total_gas_kwh:.2f} kWh)")
ax3.plot(time/3600, [t - 273.15 for t in T_indoor_gas], label="Indoor Temp (°C)", color='firebrick')
ax3.plot(time/3600, [t - 273.15 for t in T_outdoor], label="Outdoor Temp (°C)", linestyle="--", color='navy')
ax3.axhline(15, color='b', linestyle='--', alpha=0.5, label="Min (15°C)")
ax3.axhline(25, color='r', linestyle='--', alpha=0.5, label="Max (25°C)")
ax3.set_ylabel("Temperature (°C)")
ax3.legend()
ax3.grid(True)

# Plot Power
ax4.plot(time/3600, np.array(heating_power_delivered_gas)/1000, label="Heat Delivered (kW)", color='orange', alpha=0.7)
ax4.plot(time/3600, np.array(gas_input_power)/1000, label="Gas Input (kW)", color='black', linestyle='--', alpha=0.5)
ax4.set_xlabel("Time (Hours)")
ax4.set_ylabel("Power (kW)")
ax4.legend()
ax4.grid(True)

fig2.tight_layout()
plt.show()


eta_values = []

for flow_temp, measured_cop in measured_data.items():
    t_h_k = flow_temp + 273.15
    
    # Calculate Ideal Carnot COP
    carnot = get_cop(t_h_k, T_outdoor[i], 1)
    
    # Calculate Efficiency Factor (eta)
    # Since Actual COP = eta * Carnot
    # Then eta = Actual / Carnot
    eta = measured_cop / carnot
    eta_values.append(eta)
    
    print(f"{flow_temp:<10} {measured_cop:<10.2f} {carnot:<12.2f} {eta:<20.4f}")

average_eta = np.mean(eta_values)

print("-" * 60)
print(f"Recommended Average Efficiency Factor (eta): {average_eta:.4f}")

