% 空腔
Data_Cavity = xor(logical(Data_Seg), Data_Fill ); % 空腔为 1，其余为 0
% 表面积
se = strel('sphere',3);
erodedBW = imerode(Data_Fill, se);
Data_Edge = xor(Data_Fill, erodedBW); % 计算类器官表面积
clear erodedBW

Data_Fill = bwlabeln(Data_Fill);
stats = regionprops(Data_Fill, 'Area','BoundingBox','PixelIdxList');
stats = struct2cell(stats);
% 类器官数目
% Num_Analysis = length(stats);
Num_Analysis = size(stats,2);
stats_area_fill = cell2mat(stats(1,:));
stats_area_box = reshape(cell2mat(stats(2,:)),[6,Num_Analysis]);
stats_index_fill = stats(3,:);

k=0;
for j = 1:Num_Analysis
    Index_Temp = cell2mat(stats_index_fill(j));
    Volume_Temp = length(Index_Temp);
    if Volume_Temp > 10 % 过滤体积小于 10 的类器官
        k=k+1;
        LongAxis(k,1)=(stats_area_box(4,j)^2+stats_area_box(4,j)^2+stats_area_box(4,j)^2)^0.5;
        ShortAxis(k,1)=min(stats_area_box(4:6,j));
        Organoids_Volume_Fill(k,1)=Volume_Temp;
        Organoids_Volume(k,1)=length(find(Data_Seg(Index_Temp)>0));
        Organoids_Surface(k,1)=length(find(Data_Edge(Index_Temp)>0));
        Cavity_Volume(k,1)=Organoids_Volume_Fill(k)-Organoids_Volume(k);
        if  Cavity_Volume(k)>10  &&  Cavity_Volume(k)<=100
            if Cavity_Volume(k)/Organoids_Volume_Fill >=0.2
                CavityNum(k,1) = 1;
                CavityVolumeMax(k,1) = Cavity_Volume(k);
                CavityVolumeMin(k,1) = 0;
            else
                CavityNum(k,1) = 0;
                CavityVolumeMax(k,1) = 0;
                CavityVolumeMin(k,1) = 0;
                Organoids_Volume_Fill(k) = Organoids_Volume(k);
            end
        elseif Cavity_Volume(k,1) > 100
            TempCavity=zeros(512,800,800);
            TempCavity(Index_Temp)=Data_Cavity(Index_Temp);
            Tempstats = regionprops(TempCavity, 'Area');
            CavityNum(k,1)=length(Tempstats);
            if length(Tempstats)>1
                Temp_area=cell2mat(struct2cell(Tempstats));
                CavityVolumeMax(k,1) = max(Temp_area);
                CavityVolumeMin(k,1) = min(Temp_area);
            else
                 CavityVolumeMax(k,1) = Cavity_Volume(k);
                 CavityVolumeMin(k,1) = 0;
            end
        else
            CavityNum(k,1) = 0;
            CavityVolumeMax(k,1) = 0;
            CavityVolumeMin(k,1) = 0;
        end
    end
end
 
clear Index_Temp Temp_area


%% 计算类器官壁厚
Wall_Thickness = Organoids_Volume./Organoids_Surface;
%% 计算类器官空腔体积
Cavity_Volume = Organoids_Volume_Fill  - Organoids_Volume ;
%% 计算类器官球度
equ_r = (0.75*Organoids_Volume_Fill/pi).^(1/3);
pi = 3.1415926;
Equal_Surface = 4*pi*(equ_r.^2);
Sphericity = Equal_Surface./Organoids_Surface;