
import React from 'react';

interface PreviewTableProps {
  title: string;
  data: any[][] | null;
}

const PreviewTable: React.FC<PreviewTableProps> = ({ title, data }) => {
  return (
    <div>
      <h3 className="text-lg font-semibold text-slate-300 mb-3 text-center">{title}</h3>
      <div className="overflow-auto max-h-96 border border-slate-700 rounded-lg bg-slate-900/50">
        <table className="min-w-full text-sm text-left">
          <thead className="bg-slate-700 sticky top-0">
            <tr>
              {data && data[0] && data[0].map((_, index) => (
                <th key={index} className="px-3 py-2 font-medium text-slate-300 whitespace-nowrap">
                  Column {index + 1}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {data && data.length > 0 ? (
              data.map((row, rowIndex) => (
                <tr key={rowIndex} className="border-t border-slate-700 hover:bg-slate-800/50">
                  {row.map((cell, cellIndex) => (
                    <td key={cellIndex} className="px-3 py-2 text-slate-400 whitespace-nowrap">
                      {cell}
                    </td>
                  ))}
                </tr>
              ))
            ) : (
              <tr>
                <td colSpan={100} className="text-center p-8 text-slate-500">
                  {title === "After Processing" ? "Click 'Process and Download' to see the result." : "No data to display."}
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
};

export default PreviewTable;
