import os

def count_files(folder_path):
    file_count = 0
    for root, dirs, files in os.walk(folder_path):
        file_count += len(files)
    return file_count

path = r"/teamspace/studios/this_studio/data/tomato/train"   # change this
print("Total files:", count_files(path))
