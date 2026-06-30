from PIL import Image, ImageDraw, ImageFont

# Create a new image with a gradient background
width, height = 400, 400
image = Image.new('RGB', (width, height), color='white')
draw = ImageDraw.Draw(image)

# Draw a gradient-like background
for y in range(height):
    # Create a gradient from light blue to darker blue
    r = int(135 + (25 - 135) * (y / height))
    g = int(206 + (112 - 206) * (y / height))
    b = int(235 + (160 - 235) * (y / height))
    draw.line([(0, y), (width, y)], fill=(r, g, b))

# Draw a circle for the brain
brain_x, brain_y = 200, 180
brain_radius = 80
draw.ellipse([brain_x - brain_radius, brain_y - brain_radius, 
              brain_x + brain_radius, brain_y + brain_radius], 
             fill='#FF6B6B', outline='#C92A2A', width=3)

# Draw brain folds (simple curved lines)
draw.arc([brain_x - 60, brain_y - 60, brain_x + 60, brain_y + 60], 0, 180, fill='#C92A2A', width=2)
draw.arc([brain_x - 40, brain_y - 40, brain_x + 40, brain_y + 40], 0, 180, fill='#C92A2A', width=2)
draw.arc([brain_x - 20, brain_y - 20, brain_x + 20, brain_y + 20], 0, 180, fill='#C92A2A', width=2)

# Draw a heart pulse line
pulse_y = brain_y + 100
points = [(100, pulse_y), (120, pulse_y), (130, pulse_y - 15), (140, pulse_y + 15), 
          (150, pulse_y), (170, pulse_y), (180, pulse_y - 20), (190, pulse_y + 20),
          (200, pulse_y), (220, pulse_y), (240, pulse_y - 10), (250, pulse_y + 10),
          (260, pulse_y), (280, pulse_y), (300, pulse_y)]
for i in range(len(points) - 1):
    draw.line([points[i], points[i+1]], fill='#FFD700', width=3)

# Add text
try:
    # Try to use a larger font
    font = ImageFont.truetype("arial.ttf", 24)
except:
    font = ImageFont.load_default()

text = "Stroke Prediction"
bbox = draw.textbbox((0, 0), text, font=font)
text_width = bbox[2] - bbox[0]
text_x = (width - text_width) // 2
draw.text((text_x, 40), text, fill='white', font=font)

# Save the image
image.save('assets/logo.png')
print("✅ Logo created: assets/logo.png")
