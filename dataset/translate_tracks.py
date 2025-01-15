import numpy as np
import cv2
import csv
import os
import math
import time
import align_tracking_views
from os import path


def import_tracks(path, numFrames, export=False, fill_track_gaps=True, delimiter=';'):
    """
    Import all tracked paths (using blender motionExport.py) from specified folder and join them to a single array.
    Optionally, allows for export of created array containing all tracks into single .csv file

    :param path: location of exported .csv tracks
    :param numFrames: number of total analysed frames
    :param export: boolean, writes .csv file of all combined tracks if True

    :return: array of all imported tracks, row: frames, columns X / Y coordinates of individual track.
             The first column consists of the frame numbers for easier readability if exported as a single file.
    """
    print("[INFO]      importing tracks from:", path, "\n")
    files = []
    header = "frame,"  # create string of track names to write out into columns
    tracks = np.empty([numFrames + 1, 1])  # create array for all tracks
    tracks[:, 0] = np.arange(start=1, stop=numFrames + 2, step=1, dtype=int)  # insert frame numbers

    imported = 0

    # r=root, d=directories, f = files
    for r, d, f in os.walk(path):
        for file in f:
            if '.csv' in file:
                files.append(os.path.join(r, file))

                # for each new track create two "zeros" columns
                # zeros are handled as nonexistent instances
                tracks = np.append(tracks, np.zeros([numFrames + 1, 2]), axis=1)
                track_name = file.split("_")[-1][:-4]
                header += track_name + "_x," + track_name + "_y,"

                with open(files[imported]) as csv_file:
                    csv_reader = csv.reader(csv_file, delimiter=delimiter)
                    line_count = 0

                    next(csv_reader, None)  # skip the headers

                    for row in csv_reader:
                        try:
                            tracks[int(row[0]) - 1, imported * 2 + 1] = int(row[1])
                            tracks[int(row[0]) - 1, imported * 2 + 2] = int(row[2])
                            line_count += 1

                        except ValueError:
                            print(f"Skipping header: {row}")
                            continue

                    # now clean up the track, by filling any gaps
                    if fill_track_gaps:
                        last_valid = [0, 0]
                        for coord in tracks:
                            if coord[imported * 2 + 1] == 0 or coord[imported * 2 + 2] == 0:
                                coord[imported * 2 + 1] = last_valid[0]
                                coord[imported * 2 + 2] = last_valid[1]
                            else:
                                last_valid[0] = coord[imported * 2 + 1]
                                last_valid[1] = coord[imported * 2 + 2]

                    print("[INFO]      imported", str(file), f' with {line_count} points.')

                imported += 1

    tracks = tracks.astype(int)
    if export:
        np.savetxt("all_tracks.csv", tracks, delimiter=",", fmt="%d", header=header)

    print("\n[INFO]      Successfully combined the tracks of", imported, "individuals for training and display!")
    return tracks, header


def display_video(cap, tracks, show=(0, math.inf), scale=1.0, video_output_name=None, header=None):
    """
    Function displays imported footage with tracking results as overlay

    :param cap: Imported video file
    :param tracks: all imported tracks as a single array, created with import_tracks
    :param show: tuple of desired displayed frames
    :param scale: single float to up- or downscale resolution of display
    """
    tracks = (scale * tracks).astype(int)  # rescale pixel values of tracks
    # frame counter
    frame_num = show[0]

    # define the size of each tracking rectangle
    target_size = 200 * scale

    # get frame rate of imported footage
    fps = cap.get(cv2.CAP_PROP_FPS)

    # fix the seed for the same set of randomly assigned colours for each track
    np.random.seed(seed=0)
    colours = np.random.randint(low=0, high=255, size=((math.floor(((tracks.shape[1]) - 1) / 2)), 3))

    print("\n[INFO]      Displaying tracked footage!\n[INFO]      press 'q' to end display")

    # skip to desired start frame
    # Property identifier of cv2.CV_CAP_PROP_POS_FRAMES is 1, thus the first entry is 1
    cap.set(1, show[0])

    # set font from info display on frame
    font = cv2.FONT_HERSHEY_SIMPLEX

    # if video_output_name is not None:
    if os.path.exists(video_output_name):
        print("[WARNING]   the file", video_output_name, "already exists and will NOT be overwritten!")
        video_output_name = None
    else:
        out = cv2.VideoWriter(video_output_name, cv2.VideoWriter_fourcc(*'XVID'), 23.975, (1920, 1080))

    while True:  # run until no more frames are available
        time_prev = time.time()
        # return single frame (ret = boolean, frame = image)
        ret, frame = cap.read()
        if not ret:
            break

        # scale down the video
        new_height = int(np.shape(frame)[0] * scale)
        new_width = int(np.shape(frame)[1] * scale)
        frame = cv2.resize(frame, (new_width, new_height))

        # iterate through all columns and draw rectangles for all non 0 values
        for track in range(math.floor(((tracks.shape[1]) - 1) / 2)):
            if tracks[frame_num, track * 2 + 1] != 0:
                # the tracks are read as centres
                target_centre = np.asarray([tracks[frame_num, track * 2 + 1], tracks[frame_num, track * 2 + 2]])

                # invert y-axis, to fit openCV convention ( lower left -> (x=0,y=0) )
                target_centre[1] = new_height - target_centre[1]
                # define the starting and ending point of the bounding box rectangle, defined by "target_size"
                px_start = target_centre - np.asarray([math.floor(target_size / 2), math.floor(target_size / 2)])
                px_end = target_centre + np.asarray([math.floor(target_size / 2), math.floor(target_size / 2)])
                # draw the defined rectangle of the track on top of the frame
                cv2.rectangle(frame, (px_start[0], px_start[1]), (px_end[0], px_end[1]),
                              (int(colours[track, 0]), int(colours[track, 1]), int(colours[track, 2])), 2)
                # write out track number of each active track
                if header is not None:
                    track_name = header.split(",")[track * 2 + 1].split("_")[0]
                else:
                    track_name = "track: " + str(track)
                cv2.putText(frame, track_name,
                            (int(target_centre[0] - target_size / 2), int(target_centre[1] - target_size / 2 - 10)),
                            font, 0.3, (int(colours[track, 0]), int(colours[track, 1]), int(colours[track, 2])), 1,
                            cv2.LINE_AA)

        cv2.putText(frame, "frame: " + str(frame_num), (int(new_width / 2) - 100, 35),
                    font, 0.8, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow('original frame', frame)

        if frame_num > show[1]:
            break

        # enforce constant frame rate during display
        time_to_process = (time.time() - time_prev)  # compute elapsed time to enforce constant frame rate (if possible)
        if time_to_process < 1 / fps:
            time.sleep((1 / fps) - time_to_process)

        # press q to quit, i.e. exit the display
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

        frame_num += 1

        if video_output_name is not None:
            out.write(frame)

    if video_output_name is not None:
        out.release()

    cv2.destroyAllWindows()

    # always reset frame from capture at the end to avoid incorrect skips during access
    cap.set(1, 0)

    print("\n[INFO]      Reached last frame of specified video or ended by user input.\n")


def translate_tracks(refCap, targetCap, tracks, useFrame=0, header=None, multi_frame_matching=False, match_every_n=100):
    """
    Translate tracks from reference view to target view using homography estimation.
    
    Args:
        refCap: Reference video capture
        targetCap: Target video capture
        tracks: Track coordinates to translate
        useFrame: Starting frame for matching (default: 0)
        header: Track header information
        multi_frame_matching: Whether to use multiple frames for homography estimation
        match_every_n: Number of frames to skip between matches when multi_frame_matching is True
    """
    total_frames = int(refCap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if multi_frame_matching:
        print("[INFO]      Performing multi-frame homography estimation...")
        homographies = []
        weights = []
        
        # Collect homographies from multiple frames
        for frame_idx in range(0, total_frames, match_every_n):
            refCap.set(1, frame_idx)
            ret_ref, refFrame = refCap.read()
            
            targetCap.set(1, frame_idx)
            ret_target, targetFrame = targetCap.read()
            
            if not ret_ref or not ret_target:
                continue
                
            try:
                print(f"[INFO]      Processing frame {frame_idx}/{total_frames}")
                imReg, h = align_tracking_views.alignImages(refFrame, targetFrame, debug=False, flip_target=True)
                
                # Store homography and its weight (can be based on number of matches or other metrics)
                homographies.append(h)
                weights.append(1.0)  # You could modify this based on match quality
                
            except Exception as e:
                print(f"[WARNING]   Failed to estimate homography for frame {frame_idx}: {str(e)}")
                continue
        
        if not homographies:
            print("[ERROR]     Failed to estimate any valid homographies")
            return None, None
            
        # Normalize weights
        weights = np.array(weights) / sum(weights)
        
        # Compute weighted average homography
        h = np.zeros_like(homographies[0])
        for h_i, w_i in zip(homographies, weights):
            h += h_i * w_i
            
        print(f"[INFO]      Successfully combined {len(homographies)} homography estimates")
        
    else:
        # Original single-frame matching
        if useFrame >= total_frames:
            print(f"[WARNING]   Requested frame {useFrame} is beyond video length ({total_frames}). Using frame 0 instead.")
            useFrame = 0

        refCap.set(1, useFrame)
        ret_ref, refFrame = refCap.read()
        if not ret_ref or refFrame is None:
            print("[ERROR]     Could not read frame from reference video")
            return None, None

        targetCap.set(1, useFrame)
        ret_target, targetFrame = targetCap.read()
        if not ret_target or targetFrame is None:
            print("[ERROR]     Could not read frame from target video")
            return None, None

        print(f"[INFO]      Reference frame shape: {refFrame.shape}")
        print(f"[INFO]      Target frame shape: {targetFrame.shape}")
        print("[INFO]      Aligning frames...")

        imReg, h = align_tracking_views.alignImages(refFrame, targetFrame, debug=True, flip_target=True)
    
    print("[INFO]      Frames aligned!")
    print("\nTransformation matrix from homography:\n", h, "\n")

    # Rest of the function remains the same
    num_tracks = int((tracks.shape[1] - 1) / 2)
    target_tracks = tracks.copy()
    height = refFrame.shape[0]
    width = refFrame.shape[1]
    target_height = targetFrame.shape[0]
    target_width = targetFrame.shape[1]

    last_valid = np.zeros((num_tracks, 2))

    for track in range(num_tracks):
        for frame in range(tracks.shape[0]):
            if tracks[frame, (track + 1) * 2 - 1] == 0 or tracks[frame, (track + 1) * 2] == 0:
                target_tracks[frame, (track + 1) * 2 - 1] = last_valid[track][0]
                target_tracks[frame, (track + 1) * 2] = last_valid[track][1]
            else:
                x = float(tracks[frame, (track + 1) * 2 - 1])
                # cause blender uses an inverted coordinate system... took me 24 hours and Lea's intuition to realise
                y = height - float(tracks[frame, (track + 1) * 2])

                dst_x = (h[0, 0] * x + h[0, 1] * y + h[0, 2]) / (h[2, 0] * x + h[2, 1] * y + h[2, 2])
                dst_y = (h[1, 0] * x + h[1, 1] * y + h[1, 2]) / (h[2, 0] * x + h[2, 1] * y + h[2, 2])

                last_valid[track] = [dst_x, abs(dst_y - target_height)]

                target_tracks[frame, (track + 1) * 2 - 1] = dst_x
                target_tracks[frame, (track + 1) * 2] = abs(dst_y - target_height)

    target_tracks = target_tracks.astype(int)
    np.savetxt("target_tracks.csv", target_tracks, delimiter=",", fmt="%d", header=header)

    return target_tracks, h


def exportWarpedVideo(cap, h, output_name='warped_video.avi', overlay_cap=None, overlay_opacity=0.5):
    out = cv2.VideoWriter(output_name, cv2.VideoWriter_fourcc(*'XVID'), 23.975, (1920, 1080))
    cap.set(1, 0)
    if overlay_cap is not None:
        overlay_cap.set(1, 0)
        
    print("[INFO]      Exporting warped video to:", output_name)
    while True:  # run until no more frames are available
        # return single frame (ret = boolean, frame = image)
        ret, frame = cap.read()
        if not ret:
            break

        warpedFrame = cv2.warpPerspective(frame, h, (1920, 1080))

        if overlay_cap is not None:
            ret2, overlay_frame = overlay_cap.read()
            if ret2:
                # Blend the warped frame with the overlay frame
                blended = cv2.addWeighted(warpedFrame, overlay_opacity, overlay_frame, 1-overlay_opacity, 0)
                out.write(blended)
            else:
                out.write(warpedFrame)
        else:
            out.write(warpedFrame)

    out.release()


def match_video_framerate(target_cap, ref_frames, target_frames, output_path="temp_matched.avi"):
    """
    Creates a new video with matched framerate to reference video by interpolating frames.
    
    Args:
        target_cap: OpenCV VideoCapture object of the target video
        ref_frames: Number of frames in reference video
        target_frames: Number of frames in target video
        output_path: Temporary file path for the frame-matched video
        
    Returns:
        VideoCapture object of the frame-matched video
    """
    # Calculate frame ratio
    frame_ratio = target_frames / ref_frames
    
    # Get target video properties
    target_width = int(target_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    target_height = int(target_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    target_fps = target_cap.get(cv2.CAP_PROP_FPS)
    
    # Create video writer for the matched video
    out = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*'XVID'),
        target_fps,
        (target_width, target_height)
    )
    
    # Reset target video to start
    target_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    
    print(f"[INFO]      Matching video framerate (ratio: {frame_ratio:.3f})")
    print(f"[INFO]      Target frames: {target_frames}, Reference frames: {ref_frames}")
    
    for i in range(ref_frames):
        # Calculate which frame from target video we should use
        target_frame_idx = int(i * frame_ratio)
        
        # Ensure we don't exceed target video length
        if target_frame_idx >= target_frames:
            target_frame_idx = target_frames - 1
            
        # Set frame position and read frame
        target_cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame_idx)
        ret, frame = target_cap.read()
        
        if not ret:
            print(f"[WARNING]   Failed to read frame {target_frame_idx} from target video")
            continue
            
        out.write(frame)
        
        if i % 100 == 0:
            print(f"[INFO]      Processed {i}/{ref_frames} frames")
    
    out.release()
    
    # Return new VideoCapture object with matched frames
    matched_cap = cv2.VideoCapture(output_path)
    if not matched_cap.isOpened():
        print("[ERROR]     Failed to create frame-matched video")
        return None
        
    print("[INFO]      Successfully created frame-matched video")
    return matched_cap


if __name__ == "__main__":
    np.random.seed(seed=0)

    path = 'C:\\Users\\Legos\\dev\\WOLO\\dataset\\Adelina_tests\\19_7_1_top_Track'
    # load reference (tracked) video
    refFile = "C:\\Users\\Legos\\dev\\WOLO\\dataset\\Adelina_tests\\22.07 frag 12_00007213.mov"
    print("[INFO]      loading reference video :", refFile.split("\\")[-1])
    refCap = cv2.VideoCapture(refFile)
    if not refCap.isOpened():
        print("[ERROR]     Could not open reference video file")
        exit()

    # load input video (transfer tracks onto this clip)
    targetFile = "C:\\Users\\Legos\\dev\\WOLO\\dataset\\Adelina_tests\\22.07 frag 12_00000249.mov"
    print("[INFO]      loading target video:", targetFile.split("\\")[-1])
    targetCap = cv2.VideoCapture(targetFile)
    if not refCap.isOpened():
        print("[ERROR]     Could not open reference video file")
        exit()


    numFramesMax = int(refCap.get(cv2.CAP_PROP_FRAME_COUNT))
    print("Number of frames (ref):", numFramesMax)

    numFramesMax_target = int(targetCap.get(cv2.CAP_PROP_FRAME_COUNT))
    print("Number of frames (target):", numFramesMax_target)

    if numFramesMax_target != numFramesMax:
        print("[WARNING]     Videos have different frame counts. Matching framerates...")
        matched_target_cap = match_video_framerate(targetCap, numFramesMax, numFramesMax_target)
        if matched_target_cap is None:
            print("[ERROR]     Failed to match video framerates")
            exit()
        targetCap = matched_target_cap

    tracks, header = import_tracks(path, numFramesMax, export=True, delimiter=',')

    frame_start = 13

    """
    patch_export.advanced_patch_export(tracks=tracks, clip_path=refFile,
                                       frame_start=frame_start,
                                       frame_end=frame_start+10000,
                                       output_folder="MultiCamAnts_sub-datasets/DRY-LEAVES_OAK-D_patches_new", header=header,
                                       export_every_nth_frame=0, input_res=128, output_res=128)
    """

    # align two frames from the synchronised videos using homography to obtain the required rotation matrix
    translated_tracks, h = translate_tracks(refCap, targetCap, tracks, 
                                         useFrame=0, 
                                         header=header,
                                         multi_frame_matching=True,
                                         match_every_n=50)  # Match every 50 frames
    if translated_tracks is None:
        print("[ERROR] Failed to translate tracks")
        exit()


    """
    patch_export.advanced_patch_export(tracks=translated_tracks, clip_path=targetFile,
                                       frame_start=frame_start,
                                       frame_end=frame_start + 10000,
                                       output_folder="MultiCamAnts_sub-datasets/BROWN-FOREST_C920_patches", header=header,
                                       export_every_nth_frame=0, input_res=100, output_res=128)
    """

    
    # export transformed video:
    exportWarpedVideo(refCap, h, output_name='warped_' + refFile.split('.')[0].split('\\')[-1] + '.avi', 
                      overlay_cap=targetCap, overlay_opacity=0.5)

    # display video with track overlay
    display_video(refCap, tracks, show=(frame_start, frame_start + 500), scale=1,
                  video_output_name="orig_tracked.avi",
                  header=header)

    display_video(targetCap, translated_tracks, show=(frame_start, frame_start + 500), scale=1,
                  video_output_name="transfer_tracked.avi",
                  header=header)

    # release video cap at the end of the script and close all windows
    refCap.release()
    targetCap.release()

    cv2.destroyAllWindows()
