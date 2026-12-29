import numpy as np

camera_pose = np.eye(4)
camera_pose[:3, 3] = [0, 0, 1]
rotation_matrix=np.array([
            [0, 0, 1],
            [0, 1, 0],
            [-1, 0, 0]
        ])
camera_pose[:3,:3]=rotation_matrix

object_camera=np.array([0.5,0.2,2.0,1])
world_coordinates=camera_pose @ object_camera
object_world_position=world_coordinates[0:3]
verify = rotation_matrix @ object_camera[:3]

print("Rotation Matrix:",verify)
print("World Coordinates of Object:",object_world_position)
print("Shape:",object_world_position.shape)
