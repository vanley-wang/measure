clc
clear

path = 'X:/sambashare/Measure/Data/FXN/20230701/seg';
save_path = 'X:/sambashare/Measure/Data/FXN/20230701/data';

list = dir([path, '/*.raw']);
for i=1:length(list)
    Seg_SamplePath = fullfile(path, list(i).name);
    seg = fopen(Seg_SamplePath, 'rb');
    Data_Seg = fread(seg,512*800*800,'uint8');
    fclose(seg);
    Data_Seg = reshape(Data_Seg,[800,512,800]);
    Data_Seg = permute(Data_Seg, [2,1,3]);
    Data_Seg = logical(Data_Seg);

    save_name = fullfile(save_path, list(i).name(1:end-4));
    save(save_name, 'Data_Seg')
    fprintf('[%d/%d] %s Complete!\n', i, length(list), save_name)
end