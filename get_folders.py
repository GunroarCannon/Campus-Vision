import os

def get_folder_names_classic(target_directory):
    folders = []
    for item in os.listdir(target_directory):
        # We must join the path to check if the specific item is a directory
        full_path = os.path.join(target_directory, item)
        if os.path.isdir(full_path):
            folders.append(item)
    return folders

# Example usage:
print(get_folder_names_classic("./photos"))