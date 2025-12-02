#!/usr/bin/python3

from launch import LaunchDescription
from launch_ros.actions import Node
from launch import LaunchService
import argparse

def run_launch_file_with_args(depth_topic):

    semantic_node = Node(
        package='semantic_mapper',
        executable='semantic_mapper',
        name='mapper',
        output='screen',
        parameters=[
            {'use_sim_time': True},
            {'depth_topic': depth_topic}
        ]
    )

    ld_items = [semantic_node]

    ld = LaunchDescription(ld_items)
    ls = LaunchService()
    ls.include_launch_description(ld)
    ls.run()
    self.create_publisher(Marker, '/visualization_marker', 10)
        
def parse_args():
    parser = argparse.ArgumentParser(description="Launch semantic mapper for single turtlebot3.")
    parser.add_argument('--depth_topic', type=str, default='/camera/depth/image_raw', help='Depth image topic name to provide to semantic_mapper')
    args = parser.parse_args()
    
    return args.depth_topic

if __name__ == '__main__':
    depth_topic = parse_args()
    run_launch_file_with_args(depth_topic)