using System.Numerics;
using System.Text.Json;
using System.Text.RegularExpressions;
using ConsoleApp1;
using OpenCvSharp;
using YoloDotNet;
using YoloDotNet.Enums;
//using YoloDotNet.ExecutionProvider.Cuda;
using YoloDotNet.Models;
using SkiaSharp;
using YoloDotNet.ExecutionProvider.CoreML;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

class Program
{
    // ----- File Paths -----
    private static readonly string JsonPath = Path.Combine(AppContext.BaseDirectory, "Data", "bird-classifier", "config.json");
    private static readonly string PreprocessorPath = Path.Combine(AppContext.BaseDirectory, "Data", "bird-classifier", "preprocessor_config.json");
    private static readonly string ModelPath = Path.Combine(AppContext.BaseDirectory, "Data", "bird-classifier", "onnx", "model.onnx");
    private static readonly string YoloModelPath = Path.Combine(AppContext.BaseDirectory, "Data", "onnx", "yolo11n.onnx");
    private static readonly string ProcessedVideosPath = Path.Combine(AppContext.BaseDirectory, "Data", "processed-videos");
    
    // ----- Onnx Training Conditions -----
    private static Dictionary<int, string> IdLookup;
    private static float[] MeanRgb; //rgb mean values from JSON
    private static float[] StdDev; //standard deviantion from JSON
    
    // ----- Settings -----
    const float BIRD_CONFIDENCE_THRESHOLD = .25f; //min confidence to identify object
    const float BIRD_IOU_THRESHOLD = .45f; //threshold to combine intersecting identifiers
    const float SHAPE_BOX_PADDING = 1.15f;
    const float CLAHE_CLIP_LIMIT = 4.0f;
    const float SPECIES_CONFIDENCE_THRESHOLD = .95f;
    private const float IOU_MATCH_THRESHOLD = .3f; //min overlapping bird shape area to bridge bird object
    const float MAX_CENTER_DISTANCE = 150f; //max distance between bird shapes to bridge bird object
    const int MAX_MISSED_FRAMES = 15;
    
    // ----- Local Birds -----
    private static readonly HashSet<string> WisconsinBirds = new(StringComparer.OrdinalIgnoreCase)
    {
        "BLACK-CAPPED CHICKADEE",
        "NORTHERN CARDINAL",
        "BLUE JAY",
        "AMERICAN GOLDFINCH",
        "DOWNY WOODPECKER",
        "RED-BELLIED WOODPECKER",
        "HOUSE FINCH",
        "HOUSE SPARROW",
        "MOURNING DOVE",
        "DARK-EYED JUNCO",
        "AMERICAN ROBIN",
        "EUROPEAN STARLING",
        "COMMON GRACKLE",
        "RED-WINGED BLACKBIRD",
        "CROW",
        "GRAY CATBIRD",
        "CHIPPING SPARROW",
        "CEDAR WAXWING",
        "BALTIMORE ORIOLE"
    };
    
    /**
     * <summary>
     * loads ids and labels from JSON file into dictionary.
     * </summary>
     * <param name="path">path to target JSON file. must contain "id2label" property. </param>
     * <returns>A dictionary mapping int ids to label strings</returns>
     * <exception cref=""></exception>
     */
    private static Dictionary<int, string> LoadLabels(string path) 
    {
        var result = new Dictionary<int, string>();
        
        // ----- Instantiate ObjectEnumerator From JSON ----- 
        using var document = JsonDocument.Parse(File.ReadAllText(path));
        JsonElement.ObjectEnumerator enumerator;
        
        try
        {
            enumerator = document.RootElement.GetProperty("id2label").EnumerateObject();
        }
        catch (KeyNotFoundException e)
        {
            throw new KeyNotFoundException("path argument does not contain property=id2label", e);
        }
        
        // ----- Populate Dictionary -----
        while (enumerator.MoveNext())
        {
            var currentId = int.Parse(enumerator.Current.Name);
            var label = enumerator.Current.Value.ToString();
            
            result.Add(currentId, label);
        }
        return result;
    }

    /**
     * populates MeanRgb and StdDev with values from JSON at param=path
     * <param name="path">path to find JSON file at</param>
     */
    private static void PopulateColorPresets(string path)
    {
        // ----- Instantiate ObjectEnumerator From JSON ----- 
        using var document = JsonDocument.Parse(File.ReadAllText(path));
        
        var colorMeanEnumerator = document.RootElement.GetProperty("image_mean").EnumerateArray();
        var colorStdEnumerator = document.RootElement.GetProperty("image_std").EnumerateArray();

        MeanRgb =
        [
            .. document.RootElement.GetProperty("image_mean")
                .EnumerateArray()
                .Select(x => x.GetSingle())
        ];
        StdDev =
        [
            .. document.RootElement.GetProperty("image_std")
                .EnumerateArray()
                .Select(x => x.GetSingle())
        ];
    }
        
    public static void Main(string[] args)
    {
        IdLookup = LoadLabels(JsonPath);
        PopulateColorPresets(PreprocessorPath);

        // ----- Instantiate OnnxRuntime Session -----
        using var sessionOptions = new SessionOptions();
        sessionOptions.AppendExecutionProvider_CoreML(CoreMLFlags.COREML_FLAG_USE_NONE);

        using var session = new InferenceSession(ModelPath, sessionOptions);

        // ----- Terminal Input: Request Video File Path -----
        var providedPath = "";
        var validFile = false;
        var isPhoto = false;
        var emptyFrameSkip = 10;
        var pauseOnBirdLoss = false;
        var pauseOnBirdGain = false;
        var takeStep = 0;
        var skipFrame = 0;
        var printWhenOverThreshold = false;
        
        var validTfInputs = new Func<string, bool>((s) =>
        {
            if (s == "1" || s.ToLower() == "true" || s.ToLower() == "yes" || s.ToLower() == "y") return true;
            return false;
        });
        
        
        while (!validFile)
        {
            Console.Write("Input a video's file path:");
            providedPath = Console.ReadLine()?.Trim() ?? "";
            if (!File.Exists(providedPath))
            {
                Console.WriteLine("Could not find file at path.\n");
            }
            else
            {
                if (providedPath.EndsWith(".mov") || providedPath.EndsWith(".mp4"))
                { //video
                }else if (providedPath.EndsWith(".png") || providedPath.EndsWith(".jpg"))
                { //photo
                    isPhoto = true;
                }
                validFile = true;
            }
            
            
        }
        Console.WriteLine("Valid path input.\n---------------------- \n");
        
        // ----- Instantiate Video Pipeline Fields -----
        
        using var capture = isPhoto ? null : new VideoCapture(providedPath);
        
        using var currentFrame = isPhoto ? Cv2.ImRead(providedPath, ImreadModes.Color) : new Mat();

        if (isPhoto && currentFrame.Empty())
        {
            Console.WriteLine("Failed to load image.");
            return;
        }
        
        capture?.Read(currentFrame);
        Cv2.NamedWindow("Current Frame Viewport", WindowFlags.KeepRatio);
        
        using var yolo = new Yolo(new YoloOptions
        {
            ExecutionProvider = new CoreMLExecutionProvider(model: YoloModelPath, adaptive: true)
        });

        using var clahe = Cv2.CreateCLAHE(clipLimit: CLAHE_CLIP_LIMIT, tileGridSize: new Size(8, 8));
        
        var activeBirds = new List<Bird>();
        var nextBirdId =  1;
        
        // ----- Open A Terminal Thread -----
        bool running = true;
        Console.Write(">");
        var terminal = Task.Run(() =>
        {
            bool inputToTerminal = true;
            while (inputToTerminal)
            {
                Console.Write(">");
                string? input = Console.ReadLine();
                if (input == null) continue;
            
                string[] arg =  input.Split();
                if (arg.Length > 0)
                {
                    switch (arg[0])
                    {
                        case ("help"):
                            void PrintHelpLine(string commandName, string explaination)
                            {
                                Console.WriteLine(commandName.ToUpper());
                                Console.WriteLine("     " + explaination);
                            }
                            PrintHelpLine("play", "Resume video stream");
                            PrintHelpLine("pause", "Pause video stream");
                            PrintHelpLine("exit", "Exit program");
                            PrintHelpLine("skip", "Skip 1 frame (optional <int frames to skip over>");
                            PrintHelpLine("step", "Take 1 step (optional: <int frames to step through>)");
                            PrintHelpLine("playback", "Flags for playback: -bl (pause on bird loss) -bg (pause on bird gain) -s (frames to auto skip when 0 birds) -pt (print bird when over confidence threshold) ");
                            
                            PrintHelpLine("request", "Request field data: -ab (request active birds)");
                            break;
                        case "pause":
                            running = false;
                            break;
                        case "play":
                            running = true;
                            break;
                        case ">":
                            takeStep++;
                            Console.WriteLine($"Step frame");
                            break;
                        case "step":
                            try
                            {
                                takeStep = Math.Max(0, int.Parse(arg[1]));
                            }
                            catch (Exception e)
                            {
                                Console.WriteLine("Invalid command format");
                            }
                            break;
                        case "skip":
                            try
                            {
                                skipFrame = Math.Max(0, int.Parse(arg[1]));
                            }
                            catch (Exception e)
                            {
                                Console.WriteLine("Invalid command format");
                            }
                            break;
                        case "p":
                            running = !running;
                            break;
                        case ("exit"):
                            inputToTerminal = false;
                            break;
                        case ("request"):
                            switch (arg[1])
                            {
                                case ("-ab"):
                                    foreach (var bird in activeBirds)
                                    {
                                        Console.WriteLine($"{bird.Id}# {bird.BirdName} {bird.Confidence} {bird.MissedFrames}");
                                    }
                                    break;
                            }
                            break;
                        case ("playback"):
                            switch (arg[1])
                            {
                                case ("-bl"):
                                    pauseOnBirdLoss = validTfInputs(arg[2]);
                                    Console.WriteLine($"Pause on bird loss={pauseOnBirdLoss}");
                                    break;
                                case ("-bg"):
                                    pauseOnBirdGain = validTfInputs(arg[2]);
                                    Console.WriteLine($"Pause on bird gain={pauseOnBirdGain}");
                                    break;
                                case ("-s"):
                                    try
                                    {
                                        emptyFrameSkip = int.Parse(arg[2]);
                                    }
                                    catch (Exception e)
                                    {
                                        Console.WriteLine("Invalid command format");
                                    }
                                    break;
                                case ("-pt"):
                                    printWhenOverThreshold = validTfInputs(arg[2]);
                                    break;
                            }
                            break;
                        default:
                            break;
                    }
                }
            
            }
        });
        
        // ----- Video Pipeline -----
        Console.WriteLine("Opened: " + capture?.IsOpened());
        while (capture?.IsOpened() ?? false || isPhoto)
        {
            // ----- Handle Run State -----
            if (!running && takeStep == 0 && skipFrame == 0)
            {
                Thread.Sleep(50);
                continue;
            }
            if (takeStep > 0) --takeStep;
            if (skipFrame > 1)
            {
                activeBirds.Clear();
                if (!capture?.Grab() ?? false) break;
                --skipFrame;
                continue;
            }else if (skipFrame == 1) --skipFrame;
            
            if ((!(capture?.Read(currentFrame) ?? false) && !isPhoto) || currentFrame.Empty()) break;
                
            using var displayFrame = currentFrame.Clone();
            
            // ----- Identify Shape -----
            using var bgraMat = new Mat();
            Cv2.CvtColor(currentFrame, bgraMat, ColorConversionCodes.BGR2BGRA); //convert to containing alpha channel
            
            var imageInfo = new SKImageInfo(bgraMat.Width, bgraMat.Height, SKColorType.Bgra8888, SKAlphaType.Opaque); //settings for reading the image
            using var skImage = SKImage.FromPixelCopy(imageInfo, bgraMat.Data, (int)bgraMat.Step()); //convert image
            
            //create list of bird shapes
            var detections = yolo.RunObjectDetection(skImage, confidence: BIRD_CONFIDENCE_THRESHOLD, BIRD_IOU_THRESHOLD);
            var birdDetections = detections.Where(x => x.Label.Name == "bird").ToList();

            //auto frame skipping, if enabled.
            if (emptyFrameSkip > 0 && birdDetections.Count == 0 && activeBirds.Count == 0)
            {
                for (var i = 0; i < emptyFrameSkip; i++)
                {
                    if (!capture?.Grab() ?? false) break;
                }
            }
            
            // ----- Track Bird Shapes Across Frames -----
            var matchedPairs = new List<(Bird Track, ObjectDetection Detection)>(); //last frame birds matched to current frame birds
            var usedTracks = new HashSet<int>();
            var usedDetections = new HashSet<int>();
            
            // -- IoU matching --
            var iouCandidates = new List<(int TrackIdx, int DetIdx, float IoU)>();
            for (var t = 0; t < activeBirds.Count; t++)
            { //for each of last frame's birds: attempt to connect this frame's detections to last frame's birds
                for (var d = 0; d < birdDetections.Count; d++)
                {
                    var iou = CalculateIoU(activeBirds[t].Bounds, birdDetections[d].BoundingBox); //overlap between 
                    if (iou >= IOU_MATCH_THRESHOLD)
                        iouCandidates.Add((t, d, iou)); //if the intersection exceeded the threshold, match the pair
                }
            }
            
            //update fields
            foreach (var c in iouCandidates.OrderByDescending(x => x.IoU))
            {
                if (usedTracks.Contains(c.TrackIdx) || usedDetections.Contains(c.DetIdx)) continue;
                usedTracks.Add(c.TrackIdx);
                usedDetections.Add(c.DetIdx);
                matchedPairs.Add((activeBirds[c.TrackIdx],  birdDetections[c.DetIdx]));
            }
            
            // -- Distance backup check between shapes --
            var disCandidates = new List<(int TrackIdx, int DetIdx, float Dist)>();
            for (var t = 0; t < activeBirds.Count; t++)
            {
                if (usedTracks.Contains(t)) continue;
                for (var d = 0; d < birdDetections.Count; d++)
                {
                    if (usedDetections.Contains(d)) continue;
                    var dist = CalculateCenterDistance(activeBirds[t].Bounds, birdDetections[d].BoundingBox);
                    if (dist <= MAX_CENTER_DISTANCE)
                        disCandidates.Add((t, d, dist));
                }
            }
            
            //update fields
            foreach (var c in disCandidates.OrderBy(x => x.Dist))
            {
                if (usedTracks.Contains(c.TrackIdx) || usedDetections.Contains(c.DetIdx)) continue;
                usedTracks.Add(c.TrackIdx);
                usedDetections.Add(c.DetIdx);
                matchedPairs.Add((activeBirds[c.TrackIdx], birdDetections[c.DetIdx]));
            }
            
            // ----- Manage Active Birds -----
            
            // -- Handle tracked birds --
            foreach (var (track, detection) in matchedPairs)
            {
                track.Bounds = detection.BoundingBox;
                track.MissedFrames = 0;
            }

            // -- Handle missed bird frames --
            for (var t = activeBirds.Count - 1; t >= 0; t--)
            {
                if (usedTracks.Contains(t)) continue;
                
                activeBirds[t].MissedFrame();
                if (activeBirds[t].MissedFrames > MAX_MISSED_FRAMES)
                {
                    Console.WriteLine($"\nBird #{activeBirds[t].Id} ({activeBirds[t].BirdName}) left feeder.");
                    running = !pauseOnBirdLoss && running;
                    activeBirds.RemoveAt(t);
                }
            }

            // -- Track new birds --
            for (var d = 0; d < birdDetections.Count; d++)
            {
                if (usedDetections.Contains(d)) continue;

                var newBird = new Bird(nextBirdId++, DateTime.Now, birdDetections[d].BoundingBox);
                activeBirds.Add(newBird);
                matchedPairs.Add((newBird, birdDetections[d]));
                Console.WriteLine($"\nUnidentified Bird #{newBird.Id} landed at feeder.");
                running = !pauseOnBirdGain && running;
            }
            
            // ----- Identify Bird Shapes -----
            foreach (var (trackedBird, birdShape) in matchedPairs)
            {
                // ----- Create Boxes Around Shapes -----
                var box = birdShape.BoundingBox;

                var side = (int)(Math.Max(box.Width, box.Height) * SHAPE_BOX_PADDING);
                var centerX = box.Left + box.Width / 2;
                var centerY = box.Top + box.Height / 2;

                //clamp square bounds within frame
                var xBox = Math.Clamp(centerX - side / 2, 0, currentFrame.Width - 1);
                var yBox = Math.Clamp(centerY - side / 2, 0, currentFrame.Height - 1);
                var wBox = Math.Min(side, currentFrame.Width - xBox);
                var hBox = Math.Min(side, currentFrame.Height - yBox);
                
                var cropRect = new Rect(xBox, yBox, wBox, hBox);
                
                // ----- Modify Image -----
                using var clonedFrame = new Mat(currentFrame, cropRect).Clone();
                Cv2.Resize(clonedFrame, clonedFrame, new Size(260, 260), interpolation: InterpolationFlags.Area);
                
                // -- enhance contrast -----
                using var labMat = new Mat();
                Cv2.CvtColor(clonedFrame, labMat, ColorConversionCodes.BGR2Lab);
                
                Mat[] labChannels = Cv2.Split(labMat);
                try
                {
                    clahe.Apply(labChannels[0], labChannels[0]);
                    Cv2.Merge(labChannels, labMat);
                }
                finally
                {
                    foreach (var ch in labChannels) 
                        ch.Dispose();
                }
                Cv2.CvtColor(labMat, clonedFrame, ColorConversionCodes.Lab2BGR); //apply contrast changes
                Cv2.ImShow("clonedFrame", clonedFrame);
                
                // -- convert cloned frame color order --
                Cv2.CvtColor(clonedFrame, clonedFrame, ColorConversionCodes.BGR2RGB);

                
                // ----- Flip Pixel Color Order-----
                var tensor = new DenseTensor<float>([1, 3, 260, 260]);

                for (var y = 0; y < clonedFrame.Height; y++)
                {
                    for (var x = 0; x < clonedFrame.Width; x++)
                    {
                        Vec3b pixel = clonedFrame.At<Vec3b>(y, x);

                        var r = (pixel.Item0 / 255.0f - MeanRgb[0]) / StdDev[0];
                        var g = (pixel.Item1 / 255.0f - MeanRgb[1]) / StdDev[1];
                        var b = (pixel.Item2 / 255.0f - MeanRgb[2]) / StdDev[2];

                        tensor[0, 0, y, x] = r;
                        tensor[0, 1, y, x] = g;
                        tensor[0, 2, y, x] = b;
                    }
                }

                // ----- Run Inference -----
                var inputs = new List<NamedOnnxValue>
                {
                    NamedOnnxValue.CreateFromTensor("pixel_values", tensor)
                };

                using var results = session.Run(inputs);
                float[] logits = [.. results.First().AsEnumerable<float>()];

                // ----- Interpret Results -----
                var maxLogit = logits.Max();

                // get confidence weights:
                List<(string, float)> birdAndConfidence =
                [
                    .. logits.Select((val, idx)
                        => (Label: IdLookup[idx], Confidence: (float)Math.Exp(val - maxLogit)))
                ];
                
                // get percent confidence
                var sum = birdAndConfidence.Select(x => x.Item2).Sum();
                birdAndConfidence = [.. birdAndConfidence.Select(x => (x.Item1, x.Item2 / sum))];
    
                // sort results
                birdAndConfidence = [.. birdAndConfidence.OrderByDescending(x => x.Item2)];
                birdAndConfidence = [.. birdAndConfidence.Take(3)];
                
                // bird guess confidence over threshold
                if (birdAndConfidence.First().Item2 >= SPECIES_CONFIDENCE_THRESHOLD)
                {
                    var top = birdAndConfidence[0];
                    //trackedBird.BirdName = top.Item1;
                    //trackedBird.Confidence = top.Item2;
                    
                    
                    
                    // -- display --
                    if (printWhenOverThreshold)
                    {
                        Console.Write("\nFrame: ");
                        foreach (var item in birdAndConfidence)
                        {
                            Console.Write($"{item.Item1} {(item.Item2 < .01f ? "<1%" : $"{item.Item2:P1}")} ");
                        }
                    }
                }
                
                //TODO update confidence and alternative bird options
                
                // ----- Markup Frame -----
                
                var text = $"#{trackedBird.Id} {trackedBird.BirdName} {trackedBird.Confidence:P1}";
                
                var drawRect = new Rect(box.Left, box.Top, box.Width, box.Height);
                Cv2.Rectangle(displayFrame, drawRect, ScalarColorFromPercent(trackedBird.Confidence), 2);
                Cv2.PutText(
                    displayFrame,
                    text,
                    new Point(drawRect.X, Math.Max(drawRect.Y - 10, 20)),
                    HersheyFonts.HersheySimplex,
                    .7,
                    Scalar.White, 
                    2
                );
                
            }
            
            // ----- Display Frames -----
            Cv2.ImShow("Current Frame Viewport", displayFrame);
            
            // ----- Terminal Options -----
            var waitKey = Cv2.WaitKey(1);
        }
        
        // ----- Dispose Resources -----
        Cv2.DestroyAllWindows();
    }

    /**
     * Returns a scalar color based on the input percent. Returns black if less than 0, and white if greater than 1.
     * <param name="p">given percent 0&lt;=p&lt;=1</param>
     */
    private static Scalar ScalarColorFromPercent(float p)
    {
        if (p > 1f) return Scalar.White;
        if (p < 0f) return Scalar.Black;
        var intersect = SPECIES_CONFIDENCE_THRESHOLD;
        
        var r = (p + intersect) / p - 2*(intersect);
        var g = (p - intersect) / p + intersect;
        
        var result = new Scalar(0f, 255f * g, 255f * r, 0f);
        return result;
    }

    /**
     * Calculates the percentage of overlapping areas between a and b. 0 if no overlap.
     */
    private static float CalculateIoU(SKRectI a, SKRectI b)
    {
        var intersection = SKRectI.Intersect(a, b);
        if (intersection.Width <= 0 || intersection.Height <= 0) return 0f;
        var interArea = (float) (intersection.Width * intersection.Height);
        var unionArea = (float) ((a.Height * a.Width) + (b.Height * b.Width) - interArea);
        
        return unionArea > 0 ? interArea / unionArea : 0f;
    }

    /**
     * Calculates distances between centers of a and b.
     */
    private static float CalculateCenterDistance(SKRectI a, SKRectI b)
    {
        var dx = (float) (a.MidX - b.MidX);
        var dy = (float) (a.MidY - b.MidY);
        return MathF.Sqrt(dx * dx + dy * dy);
    }
}