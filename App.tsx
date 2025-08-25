
import React, { useState, useCallback, useRef } from 'react';
import Button from './components/Button';
import UploadIcon from './components/icons/UploadIcon';
import DownloadIcon from './components/icons/DownloadIcon';
import { SpinnerIcon } from './components/icons/SpinnerIcon';
import PreviewTable from './components/PreviewTable';

const App: React.FC = () => {
  const [file, setFile] = useState<File | null>(null);
  const [isProcessing, setIsProcessing] = useState<boolean>(false);
  const [statusMessage, setStatusMessage] = useState<string>('Upload an Excel file to get started.');
  const [originalData, setOriginalData] = useState<any[][] | null>(null);
  const [processedData, setProcessedData] = useState<any[][] | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const handleFileChange = (event: React.ChangeEvent<HTMLInputElement>) => {
    const uploadedFile = event.target.files?.[0];
    if (uploadedFile) {
      if (
        uploadedFile.type === 'application/vnd.ms-excel' ||
        uploadedFile.type === 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet' ||
        uploadedFile.name.endsWith('.xls') ||
        uploadedFile.name.endsWith('.xlsx')
      ) {
        setFile(uploadedFile);
        setStatusMessage(`File ready: ${uploadedFile.name}`);
        setProcessedData(null); // Clear previous results
        
        // Show preview of original file
        const reader = new FileReader();
        reader.onload = (e: ProgressEvent<FileReader>) => {
            try {
                const data = e.target?.result;
                const workbook = (window as any).XLSX.read(data, { type: 'array' });
                const firstSheetName = workbook.SheetNames[0];
                const worksheet = workbook.Sheets[firstSheetName];
                const aoa = (window as any).XLSX.utils.sheet_to_json(worksheet, { header: 1, defval: null });
                setOriginalData(aoa);
            } catch (error) {
                console.error("Error reading for preview:", error);
                setStatusMessage('Could not read file for preview.');
                setOriginalData(null);
            }
        };
        reader.readAsArrayBuffer(uploadedFile);

      } else {
        setFile(null);
        setStatusMessage('Error: Please upload a valid Excel file (.xls, .xlsx).');
        setOriginalData(null);
        setProcessedData(null);
      }
    }
     // Reset file input to allow re-uploading the same file
    if(event.target) event.target.value = '';
  };

  const triggerFileSelect = () => {
    fileInputRef.current?.click();
  };

  const processAndDownload = useCallback(() => {
    if (!file) {
      setStatusMessage('No file selected.');
      return;
    }

    if (typeof (window as any).XLSX === 'undefined') {
        setStatusMessage('Error: Excel processing library not loaded. Please check your internet connection and refresh.');
        return;
    }

    setIsProcessing(true);
    setStatusMessage('Processing file...');

    const reader = new FileReader();

    reader.onload = (e: ProgressEvent<FileReader>) => {
      try {
        const data = e.target?.result;
        const workbook = (window as any).XLSX.read(data, { type: 'array' });
        const firstSheetName = workbook.SheetNames[0];
        const worksheet = workbook.Sheets[firstSheetName];

        const aoa = (window as any).XLSX.utils.sheet_to_json(worksheet, { header: 1, defval: null });
        setOriginalData(aoa); // Ensure original data is set for preview

        if (aoa.length === 0) {
            setStatusMessage('Sheet is empty. No processing needed.');
            setIsProcessing(false);
            setProcessedData([]);
            return;
        }

        const numRows = aoa.length;
        const numCols = aoa.reduce((max, row) => Math.max(max, row?.length || 0), 0);

        // Initialize a new grid, with all cells null by default
        const newAoa = Array.from({ length: numRows }, () => Array(numCols).fill(null));
        
        // Process each column independently
        for (let j = 0; j < numCols; j++) {
            const compactedColumn = [];
            // Extract all non-empty cells from the current column
            for (let i = 0; i < numRows; i++) {
                const cellValue = aoa[i]?.[j];
                if (cellValue != null && String(cellValue).trim() !== '') {
                    compactedColumn.push(cellValue);
                }
            }

            // Place the compacted data back into the new grid at the top of the column
            for (let i = 0; i < compactedColumn.length; i++) {
                newAoa[i][j] = compactedColumn[i];
            }
        }
        
        setProcessedData(newAoa); // Set data for "After" preview

        const newWorksheet = (window as any).XLSX.utils.aoa_to_sheet(newAoa);
        const newWorkbook = (window as any).XLSX.utils.book_new();
        (window as any).XLSX.utils.book_append_sheet(newWorkbook, newWorksheet, firstSheetName);
        
        const outputData = (window as any).XLSX.write(newWorkbook, { bookType: 'xlsx', type: 'array' });
        const blob = new Blob([outputData], { type: 'application/octet-stream' });
        
        const link = document.createElement('a');
        link.href = URL.createObjectURL(blob);
        link.download = `cleaned_${file.name}`;
        document.body.appendChild(link);
        link.click();
        document.body.removeChild(link);
        URL.revokeObjectURL(link.href);

        setStatusMessage(`Successfully processed and downloaded cleaned_${file.name}`);

      } catch (error) {
        console.error("Error processing file:", error);
        setStatusMessage('An error occurred during file processing.');
      } finally {
        setIsProcessing(false);
      }
    };
    
    reader.onerror = () => {
        setStatusMessage('Failed to read the file.');
        setIsProcessing(false);
    }

    reader.readAsArrayBuffer(file);
  }, [file]);

  return (
    <div className="bg-slate-900 min-h-screen flex items-center justify-center font-sans text-white p-4">
      <div className="w-full max-w-6xl mx-auto">
          <div className="w-full bg-slate-800 rounded-2xl shadow-2xl p-8 border border-slate-700">
            <div className="text-center">
                <h1 className="text-4xl font-bold text-sky-400 mb-2">Excel Column Cleaner</h1>
                <p className="text-slate-400 mb-8">Removes all empty cells from each column, shifting the remaining data up.</p>
            </div>

            <div className="space-y-6 max-w-2xl mx-auto">
                <div 
                    className="relative border-2 border-dashed border-slate-600 rounded-lg p-8 flex flex-col items-center justify-center text-center hover:border-sky-500 transition-colors duration-300 cursor-pointer"
                    onClick={triggerFileSelect}
                    onDragOver={(e) => e.preventDefault()}
                    onDrop={(e) => {
                        e.preventDefault();
                        if (e.dataTransfer.files && e.dataTransfer.files[0]) {
                            const droppedFile = e.dataTransfer.files[0];
                            const mockEvent = { target: { files: [droppedFile] } } as unknown as React.ChangeEvent<HTMLInputElement>;
                            handleFileChange(mockEvent);
                        }
                    }}
                >
                    <UploadIcon className="w-12 h-12 text-slate-500 mb-4"/>
                    <p className="text-slate-300">
                        <span className="font-semibold text-sky-400">Click to upload</span> or drag and drop
                    </p>
                    <p className="text-xs text-slate-500 mt-1">Excel files only (.xlsx, .xls)</p>
                    <input
                        type="file"
                        ref={fileInputRef}
                        onChange={handleFileChange}
                        accept=".xlsx, .xls, application/vnd.ms-excel, application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                        className="hidden"
                    />
                </div>
              
                <p className="text-center text-sm text-slate-400 min-h-[20px]">{statusMessage}</p>

                <Button 
                  onClick={processAndDownload}
                  disabled={!file || isProcessing}
                >
                  {isProcessing ? (
                    <>
                      <SpinnerIcon className="animate-spin -ml-1 mr-3 h-5 w-5 text-white" />
                      Processing...
                    </>
                  ) : (
                    <>
                      <DownloadIcon className="w-5 h-5 mr-2" />
                      Process and Download File
                    </>
                  )}
                </Button>
            </div>
          </div>

          {originalData && (
            <div className="mt-8 bg-slate-800 rounded-2xl shadow-2xl p-8 border border-slate-700">
                <h2 className="text-2xl font-bold text-center text-sky-400 mb-4">Preview (First 50 Rows)</h2>
                <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
                    <PreviewTable title="Before Processing" data={originalData.slice(0, 50)} />
                    <PreviewTable title="After Processing" data={processedData ? processedData.slice(0, 50) : null} />
                </div>
            </div>
           )}
      </div>
    </div>
  );
};

export default App;
