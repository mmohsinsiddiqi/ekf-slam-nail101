"""
Probabilitic Robotic Exercise 2

Code author: Marta Vomlelová, Jonathan Serrano-Pérez
"""

import numpy as np
import PGM_PyLib.HMM as hmm

states = ["sunny", "cloudy", "rainy"]
obs = ["S", "C","R"]
PI = np.array( [1.,0., 0.] )	#prior probabilities
A = np.array( [[0.8, 0.2,0.0],[0.4, 0.4,0.2],[0.2, 0.6,0.2]] ) #transition probabilities
B0 = np.array( [[1,0,0],[0,1,0],[0,0,1]] ) # fully observed model
B = np.array( [[0.6,0.4,0],[0.3,0.7,0],[0,0,1]] ) #observation probabilities

# Inializating the model with all its parameters
h0 = hmm.HMM(states=states, observations=obs, prior=PI, transition=A, observation=B0)
h = hmm.HMM(states=states, observations=obs, prior=PI, transition=A, observation=B)

O_2_2 = ["S","C","C","R"] # observation sequence
# evaluating an observation sequence
print("Exercise 2.2.a Score of: {} is {}".format(O_2_2,h0.forward(O_2_2)))


O_2_3_a = ["S","C","C","R","S"] # observation sequence
result=h.forward_t(len(O_2_3_a),O_2_3_a)
print("Exercise 2.3.a Day 5 probabilities are:  {}".format(result/np.sum(result)))


O_2_3_b = ["S","S","S","R"] # observation sequence
O=O_2_3_b

#for t in range(len(O)):
#	print("Score of t={}: {}".format(t,O))
#	print(h.forward_t(t+1,O))

# obtaining the most probable state at each time t
lmps = [h.MPS(i,O) for i in range(1, len(O)+1) ]
print("Exercise 2.3b Most probable state at each time t:")
print(lmps)

# obtaining the most probable sequence of states
mpss,score = h.viterbi(O)
print("Most probable sequence of states:")
print(mpss)

