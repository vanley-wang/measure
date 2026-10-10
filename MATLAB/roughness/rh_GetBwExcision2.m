% output_image: 原图标记边缘 % border_length: 边缘点数 % border_location:边缘点坐标
function [output_image,border_length,border_location] = rh_GetBwExcision(bw_3d_mat)
    [rows, cols, deps] = size(bw_3d_mat);
    im = zeros([rows, cols, deps], "logical");
    count = 0;  % 边界点的个数
    b_loc = []; % 所有边界点的坐标
    for i = 1:rows
        
    end


    for j = 2:row-1 % 内部像素边界判断
        for k = 2:col-1
            if(bw_image(j,k)==1)
                if (bw_image(j-1,k)== 0 || bw_image(j+1,k)== 0 || bw_image(j,k-1)== 0 ||bw_image(j,k+1)== 0)
                    im(j,k) = 1; 
                    b_loc = [b_loc;[j k]];
                    count = count +1; 
                end
            end
        end
    end
    %图像边缘像素边界判断(四个角上的像素点除外)
    %第一行与最后一行像素
    for i = 2:col-1
        if(bw_image(1,i) == 1)
            if(bw_image(1,i+1) == 0 || bw_image(1,i-1) == 0 || bw_image(2,i) == 0)
                im(1,i,1) = 1; 
                b_loc = [b_loc;[1 i]];
                count = count +1;
            end
        end
        if(bw_image(row,i) == 1)
            if(bw_image(row,i+1) == 0 || bw_image(row,i-1) == 0 || bw_image(row-1,i) == 0)
                im(row,i,1) = 1; 
                b_loc = [b_loc;[row i]];
                count = count +1;
            end
        end
   end
   %第一列与最后一列像素
for i = 2:row-1
    if(bw_image(i,1) == 1)
        if (bw_image(i+1,1) == 0 || bw_image(i-1,1) == 0 || bw_image(i,2) == 0)
            im(i,1,1) = 1;
            b_loc = [b_loc;[i 1]];
            count = count +1;
        end
    end
    if(bw_image(i,col) == 1)
        if (bw_image(i+1,col) == 0 || bw_image(i-1,col) == 0 || bw_image(i,col-1) == 0)
            im(i,col,1) = 255;im(i,col,2) = 0;im(i,col,3) = 0;
            b_loc = [b_loc;[i col]];
            count = count +1;
        end
    end
end
output_image = im;
border_length = count/2;
border_location = b_loc; %所有边界点坐标
end