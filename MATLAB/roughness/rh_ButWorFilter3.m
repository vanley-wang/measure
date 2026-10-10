function [out_image, cur_psval] = rh_ButWorFilter3(image, mold, n, d)
    [rows,cols,deps] = size(image);
    fft3im = fftshift(fftn(double(image)));
    rows_range = floor(-rows/2):floor(rows/2)-1;
    cols_range = floor(-cols/2):floor(cols/2)-1;
    deps_range = floor(-deps/2):floor(deps/2)-1;
    [rowx, coly, depz] = meshgrid(rows_range,cols_range,deps_range);
    B = sqrt(2) - 1; % 定义巴特沃斯滤波器中的参数B
    Duvw = sqrt(rowx.^2 + coly.^2 + depz.^2); % 计算各点到图像中心的距离
    if mold == 'l'
        Huvw = 1 ./ (1 + B * ((Duvw ./ d).^(2 * n)));
    elseif mold == 'h'
        Huvw = 1 ./ (1 + B * ((d ./ Duvw).^(2 * n)));
    end
    out_spec_centre = fft3im.* Huvw;
    cur_psval = abs(out_spec_centre).^2;
    out_spec = ifftshift(out_spec_centre);
    out = real(ifftn(out_spec));
    out = (out - min(out(:))) / (max(out(:))-min(out(:)));
    out_image = uint8(255*out);
end