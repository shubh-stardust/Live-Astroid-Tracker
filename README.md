# Live-Astroid-Tracker
NEO 3D Map Visualization
📌 What is this Project?
This project is a Python-based tool that generates a 3D interactive visualization and overview map of Near-Earth Objects (NEOs). It allows users to explore spatial data visually in any web browser and highlight a specific target of interest for detailed inspection.

🎯 Why this Project?
Analyzing raw orbital or spatial datasets can be challenging without a clear visual representation. This tool simplifies the process by automatically converting data from a Python script into an interactive 3D HTML map and a static overview image, making it easy to inspect, share, and present without needing specialized external software.

✨ Key Features
Interactive 3D HTML Map: Generates neo_3d_map_highlighted.html, which can be opened directly in any modern web browser to zoom, rotate, and inspect objects.
Overview Snapshot: Exports neo_3d_map_overview.png for quick viewing, reports, or sharing.
Target Highlighting: Allows you to highlight a specific object or target so it stands out clearly in the 3D space.
Lightweight & Easy to Run: Simple Python script with minimal setup required.
⚙️ How It Works
Input Processing: The Python script reads the dataset and takes user parameters (such as a specific target name to highlight).
Data Computation: It computes the 3D positions and applies visual styling and highlighting logic.
Output Generation: Finally, it exports both the interactive .html visualization and the .png overview image directly to your local folder.
📂 Generated Output Files
neo_3d_map_highlighted.html — Interactive 3D visualization (open in any web browser).
neo_3d_map_overview.png — Static overview image of the 3D map.

🚀 How to Use
1. Prerequisites
Make sure you have Python 3.x installed on your system. Install the required libraries using pip (replace with the exact libraries used in your script, e.g., plotly, matplotlib, numpy, pandas):

pip install plotly numpy pandas matplotlib
2. Clone or Download the Repository
You can download the files directly from GitHub as a ZIP, or clone the repository using Git:

git clone https://github.com/[shubh-stardust]/[Live-Astroid-Tracker].git
cd [Live-Astroid-Tracker]
3. Run the Script
Execute the Python file from your terminal or VS Code:

python [Live Astroide Tracking].py
When prompted, enter the target name you want to highlight (or use the default option).
4. View the Output
Once the script finishes running:

Open neo_3d_map_highlighted.html in any web browser (Chrome, Edge, Firefox, etc.) to interact with the 3D map.
Open neo_3d_map_overview.png with any image viewer to see the overview snapshot.

📄 License
This project is licensed under the terms specified in the LICENSE file in this repository.



