"""swarmsim: a small, readable simulator for drone swarms searching collapsed buildings.

Everything is plain Python + NumPy/SciPy so it runs on a laptop CPU.
Layout:
  world.py     rubble building generator and ground truth
  dynamics.py  quadrotor motion model (planar, fixed altitude)
  sensors.py   2D lidar and thermal victim detector (line of sight)
  mapping.py   log-odds occupancy grid each drone builds
  planning.py  frontier detection, goal choice, shortest paths
  control.py   path following with a braking safety layer
  agent.py     one drone: sense -> map -> plan -> act
  sim.py       runs an episode and records metrics
  render.py    frames and GIF/MP4 of an episode
"""
