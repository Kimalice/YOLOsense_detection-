import glob
import os

files = ['app.py'] + glob.glob('templates/*.html')

for f in files:
    with open(f, 'r', encoding='utf-8') as file:
        content = file.read()
    
    orig = content
    
    # Target title
    target = 'Intelligent human fall detection and pre-fall warning system'
    
    # 1. First replace all complex/long titles with the desired one
    long_strs = [
        'YOLOsense — A real-time intelligent human fall detection and pre-fall warning system',
        'YOLOsense — A real-time intelligent human fall detection system',
        'A real-time intelligent human fall detection and pre-fall warning system',
        'YOLOsense Fall Detection System'
    ]
    for ls in long_strs:
        content = content.replace(ls, target)
        
    # 2. Then replace standalone YOLOsense
    content = content.replace('YOLOsense', target)
    
    # 3. Then replace standalone Fall Detection System
    content = content.replace('Fall Detection System', target)
    
    # 4. Clean up any duplicated phrases we might have caused
    content = content.replace(target + ' ' + target, target)
    content = content.replace(target + ' — ' + target, target)
    content = content.replace('[' + target + '] ', '') # removing the extra text from print statements
    
    if orig != content:
        with open(f, 'w', encoding='utf-8') as file:
            file.write(content)
        print(f'Updated {f}')
print("Done")
