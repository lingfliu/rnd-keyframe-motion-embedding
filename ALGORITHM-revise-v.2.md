# 算法更新设计

## 版本：V2

## 1. 核心更新

1. Kinematic keyframe modeling: a kinematic keyframe cause the posture to transit as a integral of the force over finite duration to cause the  the posture transition with confidence (force of the kinematics)
2. The impact of this keyframe should has temporal decaying distribution as sigmoid or other unilateral distribution not gaussian.
3. The number of keyframes should be dynamic and should add a loss to the number of keyframes.
4. The reconstruction model should use the summation of the background posture and the kinematic posture transition as the reconstuct posture to replace the posture seed in the posture path.
5. The transformer GNN should be applied for all the gnn network structures in the model