function stereo_to_mono_from_path(path,extension)
addpath(genpath(path))
files = dir([path,'*.',extension]);
for i=1:length(files)
    %legge il file
    [y,fs]=audioread([path,'\',files(i).name]);
    %se stereo
    if size(y,2) == 2
        %converte in mono
        yMono = sum(y,2)/2;
        %salva file mono con lo stesso nome --> lo va a sovrascrivere!
        audiowrite([path,'\',files(i).name],yMono,fs);
    end
end


    