import os
import xml.etree.ElementTree as ET
from PIL import Image

# Define the folders
annotations_folder = './datasets/PMID2019/Annotations'
jpeg_images_folder = './datasets/PMID2019/JPEGImages'
output_folder = './datasets/PMID2019/CroppedImages'

# Ensure the output folder exists
if not os.path.exists(output_folder):
    os.makedirs(output_folder)

def process_annotation_file(xml_file):
    # Parse the XML file
    tree = ET.parse(xml_file)
    root = tree.getroot()

    # Extract the filename of the image
    filename = root.find('filename').text
    image_path = os.path.join(jpeg_images_folder, filename)
    
    # Open the image
    with Image.open(image_path) as img:
        # Process each object in the XML
        for i, obj in enumerate(root.findall('object')):
            # Extract bounding box coordinates
            bndbox = obj.find('bndbox')
            xmin = int(bndbox.find('xmin').text)
            ymin = int(bndbox.find('ymin').text)
            xmax = int(bndbox.find('xmax').text)
            ymax = int(bndbox.find('ymax').text)
            
            # Crop the image
            cropped_img = img.crop((xmin, ymin, xmax, ymax))
            
            # Get the object name
            obj_name = obj.find('name').text
            obj_folder = os.path.join(output_folder, obj_name)
            
            # Create the folder if it doesn't exist
            if not os.path.exists(obj_folder):
                os.makedirs(obj_folder)
                
            # Define the new image name
            new_image_name = f"{os.path.splitext(filename)[0]}-{i}.jpg"
            new_image_path = os.path.join(obj_folder, new_image_name)
            
            # Save the cropped image
            cropped_img.save(new_image_path)

def process_all_annotations():
    # Process each XML file in the annotations folder
    for xml_file in os.listdir(annotations_folder):
        if xml_file.endswith('.xml'):
            process_annotation_file(os.path.join(annotations_folder, xml_file))

# Run the script
process_all_annotations()
