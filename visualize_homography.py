import numpy as np
import matplotlib.pyplot as plt
from view_transformer import ViewTransformer

def generate_poster_graphic():    

    transformer = ViewTransformer()  

    # Just a sample player position   
    sample_pixel_point = [850, 500]     
    mapped_meter_point = transformer.transform_point(sample_pixel_point)

    # Set up a side-by-side plot    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))    
    fig.suptitle('Perspective Transformation: Broadcast Pixels to 2D Pitch Meters', fontsize=16)   

    # The Broadcast View (Before)   
    src_poly = plt.Polygon(transformer.default_pixel_vertices, closed=True, fill=True, color='blue', alpha=0.2, edgecolor='blue')    
    ax1.add_patch(src_poly)    
    ax1.scatter(*sample_pixel_point, color='red', s=100, label='Player Position', zorder=5)      

    # Formatting Plot 1    
    ax1.set_xlim(0, 1920) 

    # As it is 1080p video    
    ax1.set_ylim(1080, 0) 

    # Invert Y axis because image pixels start top-left    
    ax1.set_title('Broadcast View (Pixels)', fontsize=14)    
    ax1.set_xlabel('Pixel X')    
    ax1.set_ylabel('Pixel Y')    
    ax1.legend()    
    ax1.grid(True, linestyle='--', alpha=0.5)    
    ax1.text(sample_pixel_point[0] + 40, sample_pixel_point[1], f"({sample_pixel_point[0]}, {sample_pixel_point[1]})", fontsize=10)  

    # PLOT 2: The 2D Radar View (After)    
    dst_poly = plt.Polygon(transformer.target_vertices, closed=True, fill=True, color='green', alpha=0.2, edgecolor='green')    
    ax2.add_patch(dst_poly)    
    ax2.scatter(*mapped_meter_point, color='red', s=100, label='Mapped Position', zorder=5)   

    # Formatting Plot 2    
    ax2.set_xlim(-5, 30) # Court length + buffer    
    ax2.set_ylim(-5, 75) # Court width + buffer    
    ax2.set_title('Real-World 2D Pitch (Meters)', fontsize=14)    
    ax2.set_xlabel('Length (Meters)')    
    ax2.set_ylabel('Width (Meters)')    
    ax2.legend()    

    ax2.grid(True, linestyle='--', alpha=0.5)    
    ax2.text(mapped_meter_point[0] + 1, mapped_meter_point[1], f"({mapped_meter_point[0]:.2f}m, {mapped_meter_point[1]:.2f}m)", fontsize=10)    
    
    plt.tight_layout()    
    plt.show()
if __name__ == "__main__":    
    generate_poster_graphic()