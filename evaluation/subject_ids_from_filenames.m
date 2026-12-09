function subjectID = subject_ids_from_filenames(filenames)
% One filename per sample in EXACTLY the same order as X and Y.
% e.g. man_1_1.png / man_1_2.png -> man_1; woman_1_1.png -> woman_1.
    filenames=string(filenames(:));
    subjectID=strings(numel(filenames),1);
    assert(~any(ismissing(filenames)),'Missing filename.');
    assert(numel(unique(filenames))==numel(filenames),'Duplicate filenames.');
    for i=1:numel(filenames)
        [~,stem]=fileparts(char(filenames(i)));
        parts=regexp(lower(stem),'^(man|woman)_(\d+)_(\d+)$','tokens','once');
        assert(~isempty(parts),'Unexpected filename: %s',char(filenames(i)));
        subjectID(i)=string(sprintf('%s_%d',parts{1},str2double(parts{2})));
    end
end
